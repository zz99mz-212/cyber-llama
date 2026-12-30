// R302 deterministic long-context KV retrieval evaluation.
//
// Classical deterministic CPU only (C++17 standard library + completed
// cyber_llama codec modules). No GPU, network, wall-clock, quantum, or
// physical-spacetime claim. Synthetic fixtures are explicitly labelled
// SYNTHETIC and are NOT live model accuracy. Optional R214 captured KV is read
// read-only through the R240 KVEX0001 parser and labelled OBSERVED-CAPTURED;
// raw captured tensors are never serialized into the receipt. Text labels,
// evidence/answer flags and query derivation on captured tasks are synthetic
// scaffolding, never a claim about the captured model's natural-language
// retrieval ability.
//
// This tool drives the R252 long_context_eval evaluator through its documented
// KvCodecCallback seam:
//   - The R252 evaluator is the metric authority for retrieval accuracy,
//     evidence recall, evidence attention-mass preservation, answer RR, bytes
//     and compression ratio (including lossless and matched prefix/suffix
//     truncation controls at equal encoded bytes).
//   - Actual completed codecs are adapted to the R252 CompressedContext
//     contract: every output row carries an original token index in strictly
//     increasing order, reconstructed row-major float keys and values, finite
//     values, and an honest encoded byte count (K wire bytes + V wire bytes).
//   - This tool additionally computes a bounded top-k overlap / top-k evidence
//     recall / top-k answer-hit / KL-like proxy directly from the same task
//     keys, query keys and policy outputs, and cross-checks its recomputation
//     against the sealed R252 per-task rows (mismatch count must be zero).
//
// Fail-closed status tokens follow R252: OBSERVED, NODATA:<reason>,
// RED:<reason>. Codec failures are mapped to typed NODATA/RED statuses; raw
// lossless fallback inside a codec is reported honestly in encoded_bytes with
// ratio < 1 and zero error, never hidden.
//
// Build privately (never the shared build):
//   g++ -std=c++17 -O2 -Wall -Wextra -Werror -Iinclude
//       tools/kv-long-context-eval/kv_long_context_eval.cpp
//       src/cyber/long_context_eval.cpp
//       src/cyber/kv_quant_ladder.cpp
//       src/cyber/kv_rot_entropy_codec.cpp
//       src/cyber/kv_mixed_precision_codec.cpp
//       src/cyber/spectral_tensor_kv.cpp
//       src/cyber/shard_kv.cpp
//       src/cyber/kv_lloyd_max_codec.cpp
//       src/cyber/spectral_kernels.cpp
//       src/cyber/kv_attention_eval.cpp
//       -o /tmp/opencode/r302/bin/kv_long_context_eval

#include "cyber_llama/kv_attention_eval.hpp"
#include "cyber_llama/kv_lloyd_max_codec.hpp"
#include "cyber_llama/kv_mixed_precision_codec.hpp"
#include "cyber_llama/kv_quant_ladder.hpp"
#include "cyber_llama/kv_rot_entropy_codec.hpp"
#include "cyber_llama/long_context_eval.hpp"
#include "cyber_llama/shard_kv.hpp"
#include "cyber_llama/spectral_tensor_kv.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace lce = cyber_llama::lce;
namespace kvquant = cyber_llama::kvquant;
namespace kvrotent = cyber_llama::kvrotent;
namespace kvmp = cyber_llama::kvmp;
namespace astr = cyber_llama::astr;
namespace shardkv = cyber_llama::shardkv;
namespace kvlloyd = cyber_llama::kvlloyd;
namespace kvae = cyber_llama::kvae;

namespace {

constexpr uint64_t kR302Seed = 0x523330324C434531ULL; // "R302LCE1"
constexpr double kProbabilityFloor = 1.0e-12;
constexpr double kCapturedQueryTargetLogit = 8.0;

// -----------------------------------------------------------------------------
// JSON helpers
// -----------------------------------------------------------------------------

std::string json_escape(const std::string & in) {
    std::string out;
    out.reserve(in.size() + 8);
    for (unsigned char ch : in) {
        switch (ch) {
            case '"':
                out += "\\\"";
                break;
            case '\\':
                out += "\\\\";
                break;
            case '\n':
                out += "\\n";
                break;
            case '\r':
                out += "\\r";
                break;
            case '\t':
                out += "\\t";
                break;
            default:
                if (ch < 0x20u) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x",
                                  static_cast<unsigned>(ch));
                    out += buf;
                } else {
                    out.push_back(static_cast<char>(ch));
                }
                break;
        }
    }
    return out;
}

std::string jstr(const std::string & s) {
    return "\"" + json_escape(s) + "\"";
}

std::string jbool(bool v) { return v ? "true" : "false"; }

std::string jdouble(double v) {
    if (!std::isfinite(v)) {
        return "null";
    }
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%.17g", v);
    return std::string(buf);
}

std::string ju64(uint64_t v) { return std::to_string(v); }

// -----------------------------------------------------------------------------
// Status mapping
// -----------------------------------------------------------------------------

lce::Status status_from_reason(const std::string & reason) {
    if (reason == "OK") {
        return lce::make_ok();
    }
    if (reason.rfind("NODATA:", 0) == 0) {
        return lce::make_nodata(reason.substr(7));
    }
    if (reason.rfind("RED:", 0) == 0) {
        return lce::make_rejected(reason.substr(4));
    }
    return lce::make_nodata(reason.empty() ? "unknown-codec-status" : reason);
}

lce::Status status_from_reason(const char * reason) {
    return status_from_reason(reason == nullptr
                                  ? std::string("unknown-codec-status")
                                  : std::string(reason));
}

// -----------------------------------------------------------------------------
// Codec adapters (K and V encoded independently; encoded_bytes = sum of wires)
// -----------------------------------------------------------------------------

// Returns typed lce::Status and on success fills `decoded` (tokens x dim) and
// `bytes` (wire bytes for this tensor).
using TensorCodecFn = std::function<lce::Status(
        const float * data, uint32_t tokens, uint32_t dim,
        std::vector<float> & decoded, uint64_t & bytes)>;

struct CodecRegistryEntry {
    std::string id;
    std::string family;
    std::string description;
    lce::Policy policy;
};

lce::Policy make_codec_policy(const std::string & id, const TensorCodecFn & fn) {
    lce::Policy p;
    p.id = id;
    p.kind = lce::PolicyKind::KvCodec;
    p.kv_codec = [id, fn](const lce::KvCache & kv) {
        lce::CompressedContext cc;
        if (kv.token_count == 0 || kv.key_dim == 0 || kv.value_dim == 0) {
            cc.status = lce::make_nodata("empty-kv-cache");
            return cc;
        }
        const size_t n = static_cast<size_t>(kv.token_count);
        if (kv.keys.size() != n * kv.key_dim ||
            kv.values.size() != n * kv.value_dim) {
            cc.status = lce::make_rejected("kv-cache-shape-mismatch");
            return cc;
        }
        std::vector<float> keys_out;
        std::vector<float> values_out;
        uint64_t key_bytes = 0;
        uint64_t value_bytes = 0;
        lce::Status ks = fn(kv.keys.data(), kv.token_count, kv.key_dim,
                            keys_out, key_bytes);
        if (!ks.ok()) {
            cc.status = ks;
            return cc;
        }
        lce::Status vs = fn(kv.values.data(), kv.token_count, kv.value_dim,
                            values_out, value_bytes);
        if (!vs.ok()) {
            cc.status = vs;
            return cc;
        }
        if (keys_out.size() != n * kv.key_dim ||
            values_out.size() != n * kv.value_dim) {
            cc.status = lce::make_rejected("codec-decode-shape-mismatch:" + id);
            return cc;
        }
        for (float v : keys_out) {
            if (!std::isfinite(v)) {
                cc.status =
                    lce::make_rejected("codec-nonfinite-key:" + id);
                return cc;
            }
        }
        for (float v : values_out) {
            if (!std::isfinite(v)) {
                cc.status =
                    lce::make_rejected("codec-nonfinite-value:" + id);
                return cc;
            }
        }
        if (key_bytes == 0 || value_bytes == 0) {
            cc.status = lce::make_rejected("codec-empty-wire:" + id);
            return cc;
        }
        cc.token_indices.resize(n);
        for (size_t i = 0; i < n; ++i) {
            cc.token_indices[i] = static_cast<uint32_t>(i);
        }
        cc.keys = std::move(keys_out);
        cc.values = std::move(values_out);
        cc.encoded_bytes = key_bytes + value_bytes;
        cc.status = lce::make_ok();
        return cc;
    };
    return p;
}

CodecRegistryEntry add_kvql(const std::string & id, uint8_t bits) {
    std::ostringstream desc;
    desc << "kv_quant_ladder KVQL block_size=32 bits=" << int(bits)
         << " symmetric rotate=true lossless_raw=false";
    TensorCodecFn fn = [bits, id](const float * data, uint32_t tokens,
                                  uint32_t dim, std::vector<float> & decoded,
                                  uint64_t & bytes) -> lce::Status {
        kvquant::KvQuantConfig c;
        c.block_size = 32;
        c.bits = bits;
        c.mode = kvquant::KvQuantMode::Symmetric;
        c.rotate = true;
        c.lossless_raw = false;
        if (!kvquant::kv_quant_config_valid(c)) {
            return lce::make_nodata("invalid-config:" + id);
        }
        const size_t n = static_cast<size_t>(tokens) * static_cast<size_t>(dim);
        std::vector<uint8_t> wire;
        kvquant::KvQuantStats st;
        const kvquant::KvQuantStatus rc =
            kvquant::kv_quant_encode(data, n, c, wire, &st);
        if (rc != kvquant::KvQuantStatus::Ok) {
            return status_from_reason(kvquant::kv_quant_status_reason(rc));
        }
        if (wire.empty()) {
            return lce::make_rejected("codec-empty-wire:" + id);
        }
        std::vector<float> dec;
        const kvquant::KvQuantStatus drc =
            kvquant::kv_quant_decode(wire.data(), wire.size(), dec, &st);
        if (drc != kvquant::KvQuantStatus::Ok) {
            return status_from_reason(kvquant::kv_quant_status_reason(drc));
        }
        if (dec.size() != n) {
            return lce::make_rejected("kvql-decode-size-mismatch");
        }
        decoded = std::move(dec);
        bytes = static_cast<uint64_t>(wire.size());
        return lce::make_ok();
    };
    return CodecRegistryEntry{id, "kv_quant_ladder", desc.str(),
                              make_codec_policy(id, fn)};
}

CodecRegistryEntry add_kvre(const std::string & id, uint8_t bits) {
    std::ostringstream desc;
    desc << "kv_rot_entropy_codec KVRE block_size=8 bits=" << int(bits)
         << " symmetric fixed rotate=true entropy/outlier/raw fallback allowed "
            "(block fits key_dim=8 main geometry; larger dims tile rows)";
    TensorCodecFn fn = [bits, id](const float * data, uint32_t tokens,
                                  uint32_t dim, std::vector<float> & decoded,
                                  uint64_t & bytes) -> lce::Status {
        kvrotent::KvRotConfig c;
        c.block_size = 8;
        c.quant_mode = kvrotent::KvRotQuantMode::Symmetric;
        c.bit_mode = kvrotent::KvRotBitMode::Fixed;
        c.bits = bits;
        c.rotate = true;
        c.scale_format = kvrotent::KvRotScaleFormat::Auto;
        c.allow_entropy = true;
        c.allow_outlier_split = true;
        c.allow_raw_fallback = true;
        c.lossless_raw = false;
        std::string why;
        if (!kvrotent::kv_rot_config_valid(c, &why)) {
            return status_from_reason(why);
        }
        std::vector<uint8_t> wire;
        kvrotent::KvRotStats st;
        const kvrotent::KvRotStatus rc =
            kvrotent::kv_rot_encode(data, tokens, dim, c, wire, &st);
        if (rc != kvrotent::KvRotStatus::Ok) {
            return status_from_reason(kvrotent::kv_rot_status_reason(rc));
        }
        if (wire.empty()) {
            return lce::make_rejected("codec-empty-wire:" + id);
        }
        std::vector<float> dec;
        uint32_t out_rows = 0;
        uint32_t out_width = 0;
        kvrotent::KvRotStats dst;
        const kvrotent::KvRotStatus drc =
            kvrotent::kv_rot_decode(wire.data(), wire.size(), dec, &out_rows,
                                    &out_width, &dst);
        if (drc != kvrotent::KvRotStatus::Ok) {
            return status_from_reason(kvrotent::kv_rot_status_reason(drc));
        }
        if (out_rows != tokens || out_width != dim ||
            dec.size() != static_cast<size_t>(tokens) * dim) {
            return lce::make_rejected("kvre-decode-shape-mismatch");
        }
        decoded = std::move(dec);
        bytes = static_cast<uint64_t>(wire.size());
        return lce::make_ok();
    };
    return CodecRegistryEntry{id, "kv_rot_entropy_codec", desc.str(),
                              make_codec_policy(id, fn)};
}

CodecRegistryEntry add_kvmp(const std::string & id, uint8_t bits) {
    const bool cap_4bit = (bits == 4);
    const double max_rel_error = cap_4bit ? 0.05 : 0.005;
    std::ostringstream desc;
    desc << "kv_mixed_precision_codec KVMP tile_size=64 flat row rotate=true "
            "entropy=true raw_tiles=true raw_fallback=true ladder="
         << (cap_4bit ? "{2,3,4,raw32}" : "{2,3,4,5,6,8,raw32}")
         << " max_rel_error=" << jdouble(max_rel_error);
    TensorCodecFn fn = [cap_4bit, max_rel_error, id](
                               const float * data, uint32_t tokens,
                               uint32_t dim, std::vector<float> & decoded,
                               uint64_t & bytes) -> lce::Status {
        kvmp::KvMpConfig c;
        c.tile_size = 64;
        c.row_width = 0;
        c.rotate = true;
        c.allow_entropy = true;
        c.allow_raw_tiles = true;
        c.allow_raw_fallback = true;
        if (cap_4bit) {
            c.allow_bits[4] = false; // W6
            c.allow_bits[5] = false; // W8
        }
        c.max_rel_error = max_rel_error;
        std::string why;
        if (!kvmp::kv_mp_config_valid(c, &why)) {
            return status_from_reason(why);
        }
        const size_t n = static_cast<size_t>(tokens) * static_cast<size_t>(dim);
        std::vector<uint8_t> wire;
        kvmp::KvMpStats st;
        const kvmp::KvMpStatus rc =
            kvmp::kv_mp_encode(data, n, c, wire, &st);
        if (rc != kvmp::KvMpStatus::Ok) {
            return status_from_reason(kvmp::kv_mp_status_reason(rc));
        }
        if (wire.empty()) {
            return lce::make_rejected("codec-empty-wire:" + id);
        }
        std::vector<float> dec;
        const kvmp::KvMpStatus drc =
            kvmp::kv_mp_decode(wire.data(), wire.size(), dec, &st);
        if (drc != kvmp::KvMpStatus::Ok) {
            return status_from_reason(kvmp::kv_mp_status_reason(drc));
        }
        if (dec.size() != n) {
            return lce::make_rejected("kvmp-decode-size-mismatch");
        }
        decoded = std::move(dec);
        bytes = static_cast<uint64_t>(wire.size());
        return lce::make_ok();
    };
    return CodecRegistryEntry{id, "kv_mixed_precision_codec", desc.str(),
                              make_codec_policy(id, fn)};
}

CodecRegistryEntry add_astr(const std::string & id) {
    const std::string desc =
        "spectral_tensor_kv ASTR max_rank=8 min_rank=0 enforce_error_budget=true "
        "max_rel_error=0.05 lossless_fallback=true block_sizes={8,16,32,64} "
        "bit_ladder={0,2,4,8} svd_oversample=4 svd_power_iters=2";
    TensorCodecFn fn = [id](const float * data, uint32_t tokens, uint32_t dim,
                            std::vector<float> & decoded,
                            uint64_t & bytes) -> lce::Status {
        astr::AstrConfig c;
        c.max_rank = 8;
        c.min_rank = 0;
        c.enforce_error_budget = true;
        c.max_rel_error = 0.05;
        c.target_ratio = 0.0;
        c.lossless_fallback = true;
        c.force_lossless = false;
        c.block_sizes = {8u, 16u, 32u, 64u};
        c.bit_ladder = {0u, 2u, 4u, 8u};
        c.svd_oversample = 4;
        c.svd_power_iters = 2;
        if (!astr::astr_config_valid(c)) {
            return lce::make_nodata("invalid-config:" + id);
        }
        std::vector<uint8_t> wire;
        astr::AstrStats st;
        const int32_t rc = astr::astr_kv_compress(data, tokens, dim, nullptr, c,
                                                  wire, &st);
        if (rc != 0) {
            return status_from_reason(astr::astr_status_reason(rc));
        }
        if (wire.empty()) {
            return lce::make_rejected("codec-empty-wire:" + id);
        }
        std::vector<float> dec;
        uint32_t out_tokens = 0;
        uint32_t out_dim = 0;
        astr::AstrStats dst;
        const int32_t drc = astr::astr_kv_decompress(
            wire.data(), wire.size(), dec, &out_tokens, &out_dim, &dst);
        if (drc != 0) {
            return status_from_reason(astr::astr_status_reason(drc));
        }
        if (out_tokens != tokens || out_dim != dim ||
            dec.size() != static_cast<size_t>(tokens) * dim) {
            return lce::make_rejected("astr-decode-shape-mismatch");
        }
        decoded = std::move(dec);
        bytes = static_cast<uint64_t>(wire.size());
        return lce::make_ok();
    };
    return CodecRegistryEntry{id, "spectral_tensor_kv", desc,
                              make_codec_policy(id, fn)};
}

CodecRegistryEntry add_shard(const std::string & id) {
    const std::string desc =
        "shard_kv SHARD max_rank=8 rank_energy_tail=0.01 group_size=32 "
        "target_residual_bits=2.0 rotate=true residual_fwht=false "
        "channel_norm=false use_qjl=false allow_lossless_fallback=true "
        "max_rel_error=1.0";
    TensorCodecFn fn = [id](const float * data, uint32_t tokens, uint32_t dim,
                            std::vector<float> & decoded,
                            uint64_t & bytes) -> lce::Status {
        shardkv::ShardKvConfig c;
        c.max_rank = 8;
        c.rank_energy_tail = 0.01;
        c.group_size = 32;
        c.target_residual_bits = 2.0;
        c.min_group_bits = 0;
        c.max_group_bits = 10;
        c.rotate = true;
        c.residual_fwht = false;
        c.channel_norm = false;
        c.use_qjl = false;
        c.qjl_projections = 0;
        c.force_lossless = false;
        c.allow_lossless_fallback = true;
        c.max_rel_error = 1.0;
        c.max_tokens = 65536;
        c.max_dim = 1024;
        c.max_elements = 1ull << 20;
        if (!shardkv::shard_kv_config_valid(c)) {
            return lce::make_nodata("invalid-config:" + id);
        }
        std::vector<uint8_t> wire;
        shardkv::ShardKvStats st;
        const shardkv::ShardKvStatus rc = shardkv::shard_kv_encode(
            data, tokens, dim, nullptr, c, wire, &st);
        if (rc != shardkv::ShardKvStatus::Ok) {
            return status_from_reason(shardkv::shard_kv_status_reason(rc));
        }
        if (wire.empty()) {
            return lce::make_rejected("codec-empty-wire:" + id);
        }
        std::vector<float> dec;
        uint32_t out_tokens = 0;
        uint32_t out_dim = 0;
        shardkv::ShardKvStats dst;
        const shardkv::ShardKvStatus drc = shardkv::shard_kv_decode(
            wire.data(), wire.size(), dec, &out_tokens, &out_dim, &dst);
        if (drc != shardkv::ShardKvStatus::Ok) {
            return status_from_reason(shardkv::shard_kv_status_reason(drc));
        }
        if (out_tokens != tokens || out_dim != dim ||
            dec.size() != static_cast<size_t>(tokens) * dim) {
            return lce::make_rejected("shard-decode-shape-mismatch");
        }
        decoded = std::move(dec);
        bytes = static_cast<uint64_t>(wire.size());
        return lce::make_ok();
    };
    return CodecRegistryEntry{id, "shard_kv", desc,
                              make_codec_policy(id, fn)};
}

CodecRegistryEntry add_lloyd(const std::string & id, uint16_t levels) {
    const uint8_t bits = (levels == 16) ? 4 : 8;
    std::ostringstream desc;
    desc << "kv_lloyd_max_codec KVLM levels=" << levels
         << " scope=shared rotate=true init=gaussian max_iters=16 "
            "exact_fallback=true max_rel_error=0 (unconstrained)";
    TensorCodecFn fn = [levels, id](const float * data, uint32_t tokens,
                                    uint32_t dim, std::vector<float> & decoded,
                                    uint64_t & bytes) -> lce::Status {
        kvlloyd::LloydConfig c;
        c.row_width = dim;
        c.levels = levels;
        c.max_iters = 16;
        c.tolerance = 1e-6;
        c.init = kvlloyd::LloydInit::Gaussian;
        c.scope = kvlloyd::LloydScope::Shared;
        c.rotate = true;
        c.exact_fallback = true;
        c.max_rel_error = 0.0;
        std::string why;
        if (!kvlloyd::lloyd_config_valid(c, &why)) {
            // Preserves the specific typed reason, e.g. non-power-of-two row
            // width for the Hadamard rotation.
            return status_from_reason(why);
        }
        const size_t n = static_cast<size_t>(tokens) * static_cast<size_t>(dim);
        std::vector<uint8_t> wire;
        kvlloyd::LloydStats st;
        const kvlloyd::LloydStatus rc =
            kvlloyd::lloyd_encode(data, n, c, wire, &st);
        if (rc != kvlloyd::LloydStatus::Ok) {
            return status_from_reason(kvlloyd::lloyd_status_reason(rc));
        }
        if (wire.empty()) {
            return lce::make_rejected("codec-empty-wire:" + id);
        }
        std::vector<float> dec;
        const kvlloyd::LloydStatus drc =
            kvlloyd::lloyd_decode(wire.data(), wire.size(), dec, &st);
        if (drc != kvlloyd::LloydStatus::Ok) {
            return status_from_reason(kvlloyd::lloyd_status_reason(drc));
        }
        if (dec.size() != n) {
            return lce::make_rejected("lloyd-decode-size-mismatch");
        }
        decoded = std::move(dec);
        bytes = static_cast<uint64_t>(wire.size());
        return lce::make_ok();
    };
    (void)bits;
    return CodecRegistryEntry{id, "kv_lloyd_max_codec", desc.str(),
                              make_codec_policy(id, fn)};
}

std::vector<CodecRegistryEntry> build_codec_registry() {
    std::vector<CodecRegistryEntry> out;
    out.push_back(add_kvql("kvql_8b_rot", 8));
    out.push_back(add_kvql("kvql_4b_rot", 4));
    out.push_back(add_kvre("kvre_8b", 8));
    out.push_back(add_kvre("kvre_4b", 4));
    out.push_back(add_kvmp("kvmp_8b_e005", 8));
    out.push_back(add_kvmp("kvmp_4b_e05", 4));
    out.push_back(add_astr("astr_rank8_e05"));
    out.push_back(add_shard("shard_r8_2b"));
    out.push_back(add_lloyd("lloyd_4b_shared", 16));
    out.push_back(add_lloyd("lloyd_8b_shared", 256));
    return out;
}

// -----------------------------------------------------------------------------
// Task builders
// -----------------------------------------------------------------------------

lce::SuiteResult make_suite(uint32_t key_dim, const std::vector<uint32_t> & lengths,
                            const std::vector<double> & depths,
                            const std::vector<uint32_t> & entities,
                            const std::vector<uint32_t> & paraphrases,
                            uint64_t seed) {
    lce::SyntheticSuiteSpec spec;
    spec.lengths = lengths;
    spec.depths = depths;
    spec.entities = entities;
    spec.paraphrases = paraphrases;
    spec.seed = seed;
    spec.key_dim = key_dim;
    return lce::make_synthetic_suite(spec);
}

struct CapturedTaskSet {
    lce::Status status;
    std::vector<lce::ContextTask> tasks;
    std::vector<std::string> skipped_slots;
    kvae::CapturedKvResult capture;
    std::string capture_status;
};

CapturedTaskSet build_captured_tasks(const std::string & capture_path,
                                     uint32_t max_slots, bool synthetic_only) {
    CapturedTaskSet out;
    if (synthetic_only) {
        out.status = lce::make_nodata("synthetic-only-skipped");
        out.capture_status = out.status.token();
        return out;
    }
    out.capture = kvae::load_captured_kv_file(capture_path);
    out.capture_status = out.capture.status.token();
    if (!out.capture.status.ok()) {
        // Preserve typed NODATA/RED status from the read-only parser.
        if (out.capture.status.code == kvae::StatusCode::NoData) {
            out.status = lce::make_nodata(out.capture.status.reason);
        } else {
            out.status = lce::make_rejected(out.capture.status.reason);
        }
        return out;
    }
    const kvae::CapturedKvBundle & bundle = out.capture.bundle;
    const uint32_t nslots =
        std::min<uint32_t>(static_cast<uint32_t>(bundle.layers.size()),
                           max_slots);
    for (uint32_t si = 0; si < nslots; ++si) {
        const kvae::CapturedKvSlot & slot = bundle.layers[si];
        const uint32_t rows = slot.rows;
        const uint32_t cols = slot.cols;
        if (rows < 8 || cols == 0 || cols > 4096u) {
            out.skipped_slots.push_back(
                "slot=" + std::to_string(slot.attn_slot) +
                ":NODATA:captured-shape-unsupported");
            continue;
        }
        if (slot.keys.size() != static_cast<size_t>(rows) * cols ||
            slot.values.size() != static_cast<size_t>(rows) * cols) {
            out.skipped_slots.push_back(
                "slot=" + std::to_string(slot.attn_slot) +
                ":RED:captured-tensor-shape-mismatch");
            continue;
        }
        // Plant synthetic evidence/answer labels on three consecutive captured
        // cells; the answer cell is spread across slots so depth is varied.
        // Query is deterministically derived from the captured answer-row key
        // so it has an evidence signal; it is not a natural-language query.
        uint32_t answer = rows / 2u;
        if (nslots > 1) {
            const uint64_t span = static_cast<uint64_t>(rows - 5u);
            answer = 2u + static_cast<uint32_t>(
                              (static_cast<uint64_t>(si) * span) /
                              static_cast<uint64_t>(nslots - 1u));
        }
        if (answer >= rows) {
            answer = rows - 1u;
        }
        if (answer < 2u) {
            out.skipped_slots.push_back(
                "slot=" + std::to_string(slot.attn_slot) +
                ":NODATA:captured-too-few-rows");
            continue;
        }
        const float * answer_key =
            slot.keys.data() + static_cast<size_t>(answer) * cols;
        double norm2 = 0.0;
        bool finite_key = true;
        for (uint32_t d = 0; d < cols; ++d) {
            const double v = static_cast<double>(answer_key[d]);
            if (!std::isfinite(v)) {
                finite_key = false;
                break;
            }
            norm2 += v * v;
        }
        if (!finite_key || !(norm2 > 1.0e-12)) {
            out.skipped_slots.push_back(
                "slot=" + std::to_string(slot.attn_slot) +
                ":NODATA:captured-degenerate-answer-key");
            continue;
        }
        const double dot_target =
            kCapturedQueryTargetLogit * std::sqrt(static_cast<double>(cols));
        const double scale = dot_target / norm2;

        lce::ContextTask task;
        task.task_id = "captured:slot_" + std::to_string(slot.attn_slot) +
                       ":R302";
        task.provenance =
            "OBSERVED-CAPTURED:r214-kv-rows;"
            "query-derived-from-captured-answer-key;"
            "labels-synthetic-text";
        task.fixture_label = "OBSERVED-CAPTURED";
        task.context_length = rows;
        task.depth = static_cast<double>(answer) /
                     static_cast<double>(rows - 1u);
        task.needle_position = answer - 2u;
        task.needle_token_count = 3u;
        task.entity_id = slot.attn_slot;
        task.paraphrase_id = 0;
        task.query_key.resize(cols);
        for (uint32_t d = 0; d < cols; ++d) {
            const double q = scale * static_cast<double>(answer_key[d]);
            if (!std::isfinite(q)) {
                task.query_key.clear();
                break;
            }
            task.query_key[d] = static_cast<float>(q);
        }
        if (task.query_key.empty()) {
            out.skipped_slots.push_back(
                "slot=" + std::to_string(slot.attn_slot) +
                ":NODATA:captured-query-nonfinite");
            continue;
        }
        const std::string answer_text =
            "captured_answer_slot_" + std::to_string(slot.attn_slot);
        task.tokens.resize(rows);
        for (uint32_t i = 0; i < rows; ++i) {
            lce::ContextToken & tok = task.tokens[i];
            const bool is_answer = (i == answer);
            const bool is_evidence =
                (i >= answer - 2u && i <= answer);
            tok.text = is_answer
                           ? answer_text
                           : ("captured_cell_slot_" +
                              std::to_string(slot.attn_slot) + "_" +
                              std::to_string(i));
            const size_t base = static_cast<size_t>(i) * cols;
            tok.key.assign(slot.keys.begin() + static_cast<long>(base),
                           slot.keys.begin() +
                               static_cast<long>(base + cols));
            tok.value.assign(slot.values.begin() + static_cast<long>(base),
                             slot.values.begin() +
                                 static_cast<long>(base + cols));
            tok.is_evidence = is_evidence;
            tok.is_answer = is_answer;
        }
        task.query_text = "synthetic structured query for captured slot " +
                          std::to_string(slot.attn_slot) + " answer cell " +
                          std::to_string(answer);
        task.expected_answer = answer_text;
        task.answer_token_index = answer;
        task.evidence_token_indices = {answer - 2u, answer - 1u, answer};
        std::string detail;
        const lce::Status v = lce::validate_task(task, &detail);
        if (!v.ok()) {
            out.skipped_slots.push_back(
                "slot=" + std::to_string(slot.attn_slot) +
                ":NODATA:captured-task-invalid:" + detail);
            continue;
        }
        out.tasks.push_back(std::move(task));
    }
    if (out.tasks.empty()) {
        out.status = lce::make_nodata(
            out.skipped_slots.empty() ? "no-captured-slots" : "no-captured-tasks");
    } else {
        out.status = lce::make_ok();
    }
    return out;
}

// -----------------------------------------------------------------------------
// Supplementary top-k / KL-like metrics (computed from same task/query/keys)
// -----------------------------------------------------------------------------

struct ProbsResult {
    lce::Status status;
    // Full original-token probability vector; 0 for tokens not retained.
    std::vector<double> by_original;
    // Retained original indices in increasing order.
    std::vector<uint32_t> retained;
};

ProbsResult compute_probs(const lce::ContextTask & task,
                          const std::vector<uint32_t> & token_indices,
                          const std::vector<float> & keys) {
    ProbsResult out;
    const size_t n = task.tokens.size();
    const size_t rows = token_indices.size();
    const size_t dim = task.query_key.size();
    out.by_original.assign(n, 0.0);
    if (rows == 0) {
        out.status = lce::make_nodata("no-retained-tokens");
        return out;
    }
    if (dim == 0 || keys.size() != rows * dim) {
        out.status = lce::make_rejected("compressed-key-shape-mismatch");
        return out;
    }
    const double inv_sqrt_dim =
        1.0 / std::sqrt(static_cast<double>(dim));
    std::vector<double> logits(rows, 0.0);
    double max_logit = -std::numeric_limits<double>::infinity();
    for (size_t r = 0; r < rows; ++r) {
        const uint32_t orig = token_indices[r];
        if (orig >= n) {
            out.status =
                lce::make_rejected("compressed-token-index-out-of-bounds");
            return out;
        }
        if (r > 0 && orig <= token_indices[r - 1]) {
            out.status = lce::make_rejected(
                "compressed-token-indices-not-strictly-increasing");
            return out;
        }
        double dot = 0.0;
        const size_t base = r * dim;
        for (size_t d = 0; d < dim; ++d) {
            dot += static_cast<double>(task.query_key[d]) *
                   static_cast<double>(keys[base + d]);
        }
        const double logit = dot * inv_sqrt_dim;
        if (!std::isfinite(logit)) {
            out.status = lce::make_rejected("nonfinite-retrieval-logit");
            return out;
        }
        logits[r] = logit;
        if (logit > max_logit) {
            max_logit = logit;
        }
    }
    double sum_exp = 0.0;
    std::vector<double> probs(rows, 0.0);
    for (size_t r = 0; r < rows; ++r) {
        const double e = std::exp(logits[r] - max_logit);
        probs[r] = e;
        sum_exp += e;
    }
    if (!(sum_exp > 0.0) || !std::isfinite(sum_exp)) {
        out.status = lce::make_rejected("invalid-softmax-sum");
        return out;
    }
    for (size_t r = 0; r < rows; ++r) {
        probs[r] /= sum_exp;
        out.by_original[token_indices[r]] = probs[r];
    }
    out.retained = token_indices;
    out.status = lce::make_ok();
    return out;
}

std::vector<uint32_t> top_k_reference(const std::vector<double> & probs,
                                      uint32_t k) {
    std::vector<uint32_t> idx;
    idx.reserve(probs.size());
    for (uint32_t i = 0; i < probs.size(); ++i) {
        idx.push_back(i);
    }
    std::sort(idx.begin(), idx.end(), [&](uint32_t a, uint32_t b) {
        if (probs[a] != probs[b]) {
            return probs[a] > probs[b];
        }
        return a < b;
    });
    if (idx.size() > k) {
        idx.resize(k);
    }
    return idx;
}

std::vector<uint32_t> top_k_retained(const std::vector<double> & probs,
                                     const std::vector<uint32_t> & retained,
                                     uint32_t k) {
    std::vector<uint32_t> idx = retained;
    std::sort(idx.begin(), idx.end(), [&](uint32_t a, uint32_t b) {
        if (probs[a] != probs[b]) {
            return probs[a] > probs[b];
        }
        return a < b;
    });
    if (idx.size() > k) {
        idx.resize(k);
    }
    return idx;
}

struct SuppMetrics {
    bool defined = false;
    double topk_overlap = 0.0;
    double topk_evidence_recall = 0.0;
    bool topk_answer_hit = false;
    double kl_like_proxy = 0.0;
    double evidence_mass = 0.0;
    double evidence_attention_preservation = 0.0;
    double answer_probability = 0.0;
    double top1_probability = 0.0;
    double answer_reciprocal_rank = 0.0;
    bool answer_token_retained = false;
    bool answer_extracted = false;
    bool retrieval_correct = false;
    uint32_t retained_tokens = 0;
    uint32_t evidence_retained = 0;
    double evidence_recall = 0.0;
    std::string extracted_answer;
};

SuppMetrics compute_supp_metrics(const lce::ContextTask & task,
                                 const ProbsResult & ref,
                                 const lce::CompressedContext & cc,
                                 uint32_t top_k,
                                 const std::vector<bool> & evidence_mask,
                                 double answer_threshold) {
    SuppMetrics m;
    ProbsResult comp =
        compute_probs(task, cc.token_indices, cc.keys);
    if (!comp.status.ok() || !ref.status.ok()) {
        return m;
    }
    m.defined = true;
    m.retained_tokens = static_cast<uint32_t>(cc.token_indices.size());
    std::vector<bool> retained_mask(task.tokens.size(), false);
    for (uint32_t idx : cc.token_indices) {
        retained_mask[idx] = true;
    }
    for (uint32_t idx : task.evidence_token_indices) {
        if (retained_mask[idx]) {
            ++m.evidence_retained;
            m.evidence_mass += comp.by_original[idx];
        }
    }
    m.evidence_recall =
        task.evidence_token_indices.empty()
            ? 0.0
            : static_cast<double>(m.evidence_retained) /
                  static_cast<double>(task.evidence_token_indices.size());
    double ref_evidence_mass = 0.0;
    for (uint32_t idx : task.evidence_token_indices) {
        if (idx < ref.by_original.size()) {
            ref_evidence_mass += ref.by_original[idx];
        }
    }
    m.evidence_attention_preservation =
        ref_evidence_mass > 0.0 ? m.evidence_mass / ref_evidence_mass : 0.0;
    m.answer_token_retained = retained_mask[task.answer_token_index];
    if (m.answer_token_retained) {
        m.answer_probability = comp.by_original[task.answer_token_index];
        size_t better_count = 0;
        for (uint32_t idx : cc.token_indices) {
            if (idx == task.answer_token_index) {
                continue;
            }
            const double pj = comp.by_original[idx];
            const double pa = m.answer_probability;
            if (pj > pa || (pj == pa && idx < task.answer_token_index)) {
                ++better_count;
            }
        }
        m.answer_reciprocal_rank =
            1.0 / static_cast<double>(better_count + 1u);
    }
    // Top-1 on retained rows, ties ascending original index.
    size_t top1_row = 0;
    double top1_prob = -1.0;
    uint32_t top1_idx = 0;
    for (size_t r = 0; r < cc.token_indices.size(); ++r) {
        const uint32_t idx = cc.token_indices[r];
        const double p = comp.by_original[idx];
        if (p > top1_prob ||
            (p == top1_prob && idx < top1_idx)) {
            top1_prob = p;
            top1_idx = idx;
            top1_row = r;
        }
    }
    (void)top1_row;
    m.top1_probability = top1_prob;
    if (top1_prob >= answer_threshold) {
        m.answer_extracted = true;
        m.extracted_answer = task.tokens[top1_idx].text;
    }
    m.retrieval_correct =
        m.answer_extracted && m.extracted_answer == task.expected_answer;

    // Top-k overlap between reference top-k and compressed retained top-k.
    const std::vector<uint32_t> ref_top =
        top_k_reference(ref.by_original, top_k);
    const std::vector<uint32_t> comp_top =
        top_k_retained(comp.by_original, cc.token_indices, top_k);
    uint32_t overlap = 0;
    for (uint32_t a : ref_top) {
        if (std::find(comp_top.begin(), comp_top.end(), a) != comp_top.end()) {
            ++overlap;
        }
    }
    m.topk_overlap =
        top_k == 0 ? 0.0
                   : static_cast<double>(overlap) /
                         static_cast<double>(top_k);
    uint32_t ev_top = 0;
    for (uint32_t a : comp_top) {
        if (a < evidence_mask.size() && evidence_mask[a]) {
            ++ev_top;
        }
    }
    m.topk_evidence_recall =
        task.evidence_token_indices.empty()
            ? 0.0
            : static_cast<double>(ev_top) /
                  static_cast<double>(task.evidence_token_indices.size());
    m.topk_answer_hit =
        std::find(comp_top.begin(), comp_top.end(),
                  task.answer_token_index) != comp_top.end();

    // Forward KL-like proxy over the full original token support, with a
    // documented finite floor when a token was evicted (q = 0).
    double kl = 0.0;
    for (size_t i = 0; i < task.tokens.size(); ++i) {
        const double p = ref.by_original[i];
        if (!(p > 0.0)) {
            continue;
        }
        double q = comp.by_original[i];
        if (q < kProbabilityFloor) {
            q = kProbabilityFloor;
        }
        kl += p * std::log(p / q);
    }
    m.kl_like_proxy = kl;
    return m;
}

lce::CompressedContext identity_cc(const lce::ContextTask & task,
                                   const lce::KvCache & kv) {
    lce::CompressedContext cc;
    cc.status = lce::make_ok();
    cc.encoded_bytes = lce::raw_kv_bytes(task);
    cc.token_indices.resize(kv.token_count);
    for (uint32_t i = 0; i < kv.token_count; ++i) {
        cc.token_indices[i] = i;
    }
    cc.keys = kv.keys;
    cc.values = kv.values;
    return cc;
}

lce::CompressedContext truncate_cc(const lce::ContextTask & task,
                                   const lce::KvCache & kv, uint64_t keep,
                                   lce::TruncationSide side) {
    lce::CompressedContext cc;
    const uint64_t n = static_cast<uint64_t>(task.tokens.size());
    if (keep > n) {
        keep = n;
    }
    if (keep == 0) {
        cc.status = lce::make_nodata("no-retained-tokens");
        return cc;
    }
    const uint64_t start =
        (side == lce::TruncationSide::KeepPrefix) ? 0 : (n - keep);
    cc.status = lce::make_ok();
    cc.encoded_bytes = keep * lce::raw_token_bytes(task);
    cc.token_indices.resize(static_cast<size_t>(keep));
    cc.keys.resize(static_cast<size_t>(keep) * kv.key_dim);
    cc.values.resize(static_cast<size_t>(keep) * kv.value_dim);
    for (uint64_t i = 0; i < keep; ++i) {
        const uint32_t src = static_cast<uint32_t>(start + i);
        cc.token_indices[static_cast<size_t>(i)] = src;
        for (uint32_t d = 0; d < kv.key_dim; ++d) {
            cc.keys[static_cast<size_t>(i) * kv.key_dim + d] =
                kv.keys[static_cast<size_t>(src) * kv.key_dim + d];
        }
        for (uint32_t d = 0; d < kv.value_dim; ++d) {
            cc.values[static_cast<size_t>(i) * kv.value_dim + d] =
                kv.values[static_cast<size_t>(src) * kv.value_dim + d];
        }
    }
    return cc;
}

lce::CompressedContext apply_policy_supp(const lce::Policy & policy,
                                         const lce::ContextTask & task,
                                         const lce::KvCache & kv) {
    try {
        switch (policy.kind) {
            case lce::PolicyKind::LosslessBaseline:
                if (policy.kv_codec) {
                    return policy.kv_codec(kv);
                }
                return identity_cc(task, kv);
            case lce::PolicyKind::KvCodec:
                return policy.kv_codec(kv);
            case lce::PolicyKind::ContextTransform:
                return policy.context_transform(task);
            case lce::PolicyKind::TruncationControl:
                return truncate_cc(task, kv, policy.truncation_keep_tokens,
                                   policy.truncation_side);
        }
    } catch (const std::exception &) {
        lce::CompressedContext cc;
        cc.status = lce::make_rejected("codec-exception");
        return cc;
    } catch (...) {
        lce::CompressedContext cc;
        cc.status = lce::make_rejected("codec-exception-unknown");
        return cc;
    }
    lce::CompressedContext cc;
    cc.status = lce::make_rejected("invalid-policy-kind");
    return cc;
}

// Reference probabilities for all tokens plus evidence stats.
struct RefInfo {
    bool ok = false;
    ProbsResult probs;
    double evidence_mass = 0.0;
    double evidence_lift = 0.0;
    std::vector<bool> evidence_mask;
};

RefInfo compute_ref(const lce::ContextTask & task) {
    RefInfo ref;
    ref.evidence_mask.assign(task.tokens.size(), false);
    for (uint32_t idx : task.evidence_token_indices) {
        if (idx < ref.evidence_mask.size()) {
            ref.evidence_mask[idx] = true;
        }
    }
    const lce::KvCache kv = [&] {
        lce::KvCache c;
        lce::task_to_kv_cache(task, c);
        return c;
    }();
    std::vector<uint32_t> all(task.tokens.size());
    for (size_t i = 0; i < all.size(); ++i) {
        all[i] = static_cast<uint32_t>(i);
    }
    ref.probs = compute_probs(task, all, kv.keys);
    if (!ref.probs.status.ok()) {
        return ref;
    }
    for (uint32_t idx : task.evidence_token_indices) {
        ref.evidence_mass += ref.probs.by_original[idx];
    }
    const double uniform_fraction =
        task.tokens.empty()
            ? 0.0
            : static_cast<double>(task.evidence_token_indices.size()) /
                  static_cast<double>(task.tokens.size());
    ref.evidence_lift =
        uniform_fraction > 0.0 ? ref.evidence_mass / uniform_fraction : 0.0;
    ref.ok = true;
    return ref;
}

struct SuppRow {
    std::string task_id;
    std::string policy_id;
    std::string policy_kind;
    bool is_control = false;
    bool is_matched_control = false;
    std::string matched_policy_id;
    std::string status_token;
    bool metrics_defined = false;
    SuppMetrics m;
};

struct SuppPolicyAgg {
    std::string policy_id;
    std::string policy_kind;
    bool is_control = false;
    bool is_matched_control = false;
    std::string matched_policy_id;
    bool metrics_defined = false;
    uint32_t tasks_total = 0;
    uint32_t tasks_defined = 0;
    uint32_t tasks_nodata = 0;
    uint32_t tasks_rejected = 0;
    double mean_topk_overlap = 0.0;
    double mean_topk_evidence_recall = 0.0;
    double mean_topk_answer_hit_rate = 0.0;
    double mean_kl_like_proxy = 0.0;
    double max_kl_like_proxy = 0.0;
    double mean_evidence_attention_preservation = 0.0;
    double mean_evidence_recall = 0.0;
    double mean_answer_reciprocal_rank = 0.0;
};

struct CrossCheck {
    uint64_t rows_checked = 0;
    uint64_t mismatches = 0;
    std::string first_mismatch;
    uint64_t codec_status_nodata = 0;
    uint64_t codec_status_red = 0;
    uint64_t callback_outputs_checked = 0;
    uint64_t callback_contract_violations = 0;
    std::string first_contract_violation;
};

bool close_double(double a, double b) {
    const double scale = std::max(1.0, std::max(std::fabs(a), std::fabs(b)));
    return std::fabs(a - b) <= 1.0e-9 * scale;
}

void record_mismatch(CrossCheck & xc, const std::string & detail) {
    ++xc.mismatches;
    if (xc.first_mismatch.empty()) {
        xc.first_mismatch = detail;
    }
}

void record_contract_violation(CrossCheck & xc, const std::string & detail) {
    ++xc.callback_contract_violations;
    if (xc.first_contract_violation.empty()) {
        xc.first_contract_violation = detail;
    }
}

bool check_callback_contract(const lce::CompressedContext & cc,
                             uint32_t token_count, uint32_t key_dim,
                             uint32_t value_dim) {
    if (!cc.status.ok()) {
        return false;
    }
    if (cc.encoded_bytes == 0 || cc.token_indices.empty()) {
        return false;
    }
    const size_t rows = cc.token_indices.size();
    if (cc.keys.size() != rows * key_dim ||
        cc.values.size() != rows * value_dim) {
        return false;
    }
    for (size_t r = 0; r < rows; ++r) {
        const uint32_t idx = cc.token_indices[r];
        if (idx >= token_count) {
            return false;
        }
        if (r > 0 && idx <= cc.token_indices[r - 1]) {
            return false;
        }
    }
    for (float v : cc.keys) {
        if (!std::isfinite(v)) {
            return false;
        }
    }
    for (float v : cc.values) {
        if (!std::isfinite(v)) {
            return false;
        }
    }
    return true;
}

struct PrefixControlAgg {
    std::string policy_id;
    bool metrics_defined = false;
    uint32_t tasks_total = 0;
    uint32_t tasks_defined = 0;
    uint32_t tasks_nodata = 0;
    double retrieval_accuracy = 0.0;
    double evidence_recall = 0.0;
    double evidence_attention_preservation = 0.0;
    double mean_topk_overlap = 0.0;
    double mean_topk_evidence_recall = 0.0;
    double mean_topk_answer_hit_rate = 0.0;
    double mean_kl_like_proxy = 0.0;
    double max_kl_like_proxy = 0.0;
};

struct SupplementEval {
    std::vector<SuppRow> rows;
    std::vector<SuppPolicyAgg> aggregates;
    std::vector<PrefixControlAgg> prefix_controls;
    CrossCheck cross_check;
};

void verify_against_r252_row(const lce::TaskPolicyResult & r252row,
                             const lce::CompressedContext & cc,
                             const SuppMetrics & sm,
                             CrossCheck & xc, const std::string & tag) {
    ++xc.rows_checked;
    if (!cc.status.ok()) {
        record_mismatch(xc, tag + ":supp-status-" + cc.status.token());
        return;
    }
    if (r252row.encoded_bytes != cc.encoded_bytes) {
        record_mismatch(xc, tag + ":encoded_bytes");
    }
    if (r252row.retained_tokens !=
        static_cast<uint32_t>(cc.token_indices.size())) {
        record_mismatch(xc, tag + ":retained_tokens");
    }
    if (!close_double(r252row.evidence_recall, sm.evidence_recall)) {
        record_mismatch(xc, tag + ":evidence_recall");
    }
    if (!close_double(r252row.evidence_attention_preservation,
                      sm.evidence_attention_preservation)) {
        record_mismatch(xc, tag + ":evidence_attention_preservation");
    }
    if (!close_double(r252row.answer_probability, sm.answer_probability)) {
        record_mismatch(xc, tag + ":answer_probability");
    }
    if (!close_double(r252row.top1_probability, sm.top1_probability)) {
        record_mismatch(xc, tag + ":top1_probability");
    }
    if (!close_double(r252row.answer_reciprocal_rank,
                      sm.answer_reciprocal_rank)) {
        record_mismatch(xc, tag + ":answer_reciprocal_rank");
    }
    if (r252row.answer_token_retained != sm.answer_token_retained ||
        r252row.answer_extracted != sm.answer_extracted ||
        r252row.retrieval_correct != sm.retrieval_correct ||
        r252row.extracted_answer != sm.extracted_answer) {
        record_mismatch(xc, tag + ":answer_extraction");
    }
}

SupplementEval evaluate_supplemental(
        const lce::EvalRequest & request, const lce::EvalReport & report,
        uint32_t top_k) {
    SupplementEval out;
    // Map (task_id, policy_id) -> R252 row.
    std::map<std::string, const lce::TaskPolicyResult *> row_map;
    for (const lce::TaskPolicyResult & r : report.task_results) {
        row_map[r.task_id + "\n" + r.policy_id] = &r;
    }
    // Aggregate scaffolding in R252 policy order.
    for (const lce::PolicyAggregate & pa : report.policies) {
        SuppPolicyAgg a;
        a.policy_id = pa.policy_id;
        a.policy_kind = lce::policy_kind_name(pa.policy_kind);
        a.is_control = pa.is_control;
        a.is_matched_control = pa.is_matched_control;
        a.matched_policy_id = pa.matched_policy_id;
        out.aggregates.push_back(a);
    }
    std::map<std::string, size_t> agg_index;
    for (size_t i = 0; i < out.aggregates.size(); ++i) {
        agg_index[out.aggregates[i].policy_id] = i;
    }
    std::map<std::string, size_t> prefix_index;
    for (const lce::Policy & p : request.policies) {
        if (lce::is_control_policy_kind(p.kind)) {
            continue;
        }
        PrefixControlAgg pa;
        pa.policy_id = p.id;
        prefix_index[p.id] = out.prefix_controls.size();
        out.prefix_controls.push_back(std::move(pa));
    }
    struct Acc {
        double topk_overlap = 0.0;
        double topk_evidence_recall = 0.0;
        double topk_answer_hit = 0.0;
        double kl = 0.0;
        double max_kl = 0.0;
        double preservation = 0.0;
        double evidence_recall = 0.0;
        double rr = 0.0;
        double accuracy = 0.0;
        bool have_max = false;
    };
    std::vector<Acc> accs(out.aggregates.size());
    std::vector<Acc> prefix_accs(out.prefix_controls.size());

    auto add_row = [&](const lce::ContextTask & task, const lce::Policy & p,
                       bool is_matched, const std::string & matched_id,
                       const lce::TaskPolicyResult * r252row,
                       const lce::CompressedContext * cc,
                       const RefInfo & ref) {
        SuppRow sr;
        sr.task_id = task.task_id;
        sr.policy_id = p.id;
        sr.policy_kind = lce::policy_kind_name(p.kind);
        sr.is_control = is_matched || lce::is_control_policy_kind(p.kind);
        sr.is_matched_control = is_matched;
        sr.matched_policy_id = matched_id;
        if (r252row != nullptr) {
            sr.status_token = r252row->status.token();
        }
        if (r252row != nullptr && r252row->metrics_defined && cc != nullptr &&
            ref.ok && cc->status.ok()) {
            sr.m = compute_supp_metrics(task, ref.probs, *cc, top_k,
                                        ref.evidence_mask,
                                        request.answer_probability_threshold);
            sr.metrics_defined = sr.m.defined;
        }
        if (!sr.metrics_defined) {
            if (r252row != nullptr &&
                r252row->status.code == lce::StatusCode::NoData) {
                ++out.cross_check.codec_status_nodata;
            } else if (r252row != nullptr &&
                       r252row->status.code == lce::StatusCode::Rejected) {
                ++out.cross_check.codec_status_red;
            }
        }
        const auto it = agg_index.find(sr.policy_id);
        if (it != agg_index.end()) {
            SuppPolicyAgg & a = out.aggregates[it->second];
            ++a.tasks_total;
            if (sr.metrics_defined) {
                ++a.tasks_defined;
                Acc & ac = accs[it->second];
                ac.topk_overlap += sr.m.topk_overlap;
                ac.topk_evidence_recall += sr.m.topk_evidence_recall;
                ac.topk_answer_hit += sr.m.topk_answer_hit ? 1.0 : 0.0;
                ac.kl += sr.m.kl_like_proxy;
                if (!ac.have_max || sr.m.kl_like_proxy > ac.max_kl) {
                    ac.max_kl = sr.m.kl_like_proxy;
                    ac.have_max = true;
                }
                ac.preservation += sr.m.evidence_attention_preservation;
                ac.evidence_recall += sr.m.evidence_recall;
                ac.rr += sr.m.answer_reciprocal_rank;
                ac.accuracy += sr.m.retrieval_correct ? 1.0 : 0.0;
            } else if (sr.status_token.rfind("NODATA:", 0) == 0) {
                ++a.tasks_nodata;
            } else if (sr.status_token.rfind("RED:", 0) == 0) {
                ++a.tasks_rejected;
            }
        }
        if (r252row != nullptr) {
            if (r252row->metrics_defined) {
                if (cc != nullptr) {
                    verify_against_r252_row(*r252row, *cc, sr.m,
                                            out.cross_check,
                                            task.task_id + "/" + p.id);
                } else {
                    ++out.cross_check.rows_checked;
                    record_mismatch(out.cross_check,
                                    task.task_id + "/" + p.id +
                                        ":missing-supp-compressed-context");
                }
            } else {
                // Typed NODATA/RED row: no metric comparison applies; count it
                // as cross-checked status-only.
                ++out.cross_check.rows_checked;
            }
        }
        out.rows.push_back(std::move(sr));
    };

    for (const lce::ContextTask & task : request.tasks) {
        lce::KvCache kv;
        if (!lce::task_to_kv_cache(task, kv).ok()) {
            continue;
        }
        RefInfo ref = compute_ref(task);
        const uint64_t token_bytes = lce::raw_token_bytes(task);
        for (const lce::Policy & p : request.policies) {
            const lce::TaskPolicyResult * row = nullptr;
            const auto it = row_map.find(task.task_id + "\n" + p.id);
            if (it != row_map.end()) {
                row = it->second;
            }
            lce::CompressedContext primary_cc;
            bool have_primary_cc = false;
            if (row != nullptr && row->metrics_defined && ref.ok) {
                primary_cc = apply_policy_supp(p, task, kv);
                have_primary_cc = true;
                if (p.kind == lce::PolicyKind::KvCodec) {
                    ++out.cross_check.callback_outputs_checked;
                    if (!check_callback_contract(primary_cc, kv.token_count,
                                                 kv.key_dim, kv.value_dim)) {
                        record_contract_violation(
                            out.cross_check,
                            task.task_id + "/" + p.id + ":primary");
                    }
                }
            }
            add_row(task, p, false, "", row,
                    have_primary_cc ? &primary_cc : nullptr, ref);

            // Supplemental prefix truncation control at equal encoded bytes to
            // complement R252's configured-side matched control (keep_suffix).
            if (!lce::is_control_policy_kind(p.kind)) {
                const auto pit = prefix_index.find(p.id);
                if (pit != prefix_index.end()) {
                    PrefixControlAgg & pa = out.prefix_controls[pit->second];
                    ++pa.tasks_total;
                    bool defined = false;
                    if (row != nullptr && row->metrics_defined && ref.ok &&
                        token_bytes > 0) {
                        const uint64_t keep = row->encoded_bytes / token_bytes;
                        lce::CompressedContext pcc =
                            truncate_cc(task, kv, keep,
                                        lce::TruncationSide::KeepPrefix);
                        if (pcc.status.ok()) {
                            SuppMetrics pm = compute_supp_metrics(
                                task, ref.probs, pcc, top_k,
                                ref.evidence_mask,
                                request.answer_probability_threshold);
                            if (pm.defined) {
                                defined = true;
                                ++pa.tasks_defined;
                                Acc & ac = prefix_accs[pit->second];
                                ac.accuracy += pm.retrieval_correct ? 1.0 : 0.0;
                                ac.evidence_recall += pm.evidence_recall;
                                ac.preservation +=
                                    pm.evidence_attention_preservation;
                                ac.topk_overlap += pm.topk_overlap;
                                ac.topk_evidence_recall +=
                                    pm.topk_evidence_recall;
                                ac.topk_answer_hit +=
                                    pm.topk_answer_hit ? 1.0 : 0.0;
                                ac.kl += pm.kl_like_proxy;
                                if (!ac.have_max ||
                                    pm.kl_like_proxy > ac.max_kl) {
                                    ac.max_kl = pm.kl_like_proxy;
                                    ac.have_max = true;
                                }
                            }
                        }
                    }
                    if (!defined) {
                        ++pa.tasks_nodata;
                    }
                }
            }

            // Matched truncation control for non-control policies.
            if (!lce::is_control_policy_kind(p.kind)) {
                const std::string mid = "matched_truncation:" + p.id;
                lce::Policy matched_policy;
                matched_policy.id = mid;
                matched_policy.kind = lce::PolicyKind::TruncationControl;
                matched_policy.truncation_side =
                    request.matched_truncation_side;
                const lce::TaskPolicyResult * mrow = nullptr;
                const auto mit = row_map.find(task.task_id + "\n" + mid);
                if (mit != row_map.end()) {
                    mrow = mit->second;
                }
                if (mrow == nullptr) {
                    continue;
                }
                lce::CompressedContext mcc;
                bool have_mcc = false;
                if (mrow->metrics_defined && ref.ok && row != nullptr &&
                    row->metrics_defined && token_bytes > 0) {
                    const uint64_t keep = row->encoded_bytes / token_bytes;
                    mcc = truncate_cc(task, kv, keep,
                                      request.matched_truncation_side);
                    have_mcc = true;
                }
                add_row(task, matched_policy, true, p.id, mrow,
                        have_mcc ? &mcc : nullptr, ref);
            }
        }
    }

    for (size_t i = 0; i < out.aggregates.size(); ++i) {
        SuppPolicyAgg & a = out.aggregates[i];
        const Acc & ac = accs[i];
        if (a.tasks_defined > 0) {
            a.metrics_defined = true;
            const double d = static_cast<double>(a.tasks_defined);
            a.mean_topk_overlap = ac.topk_overlap / d;
            a.mean_topk_evidence_recall = ac.topk_evidence_recall / d;
            a.mean_topk_answer_hit_rate = ac.topk_answer_hit / d;
            a.mean_kl_like_proxy = ac.kl / d;
            a.max_kl_like_proxy = ac.max_kl;
            a.mean_evidence_attention_preservation = ac.preservation / d;
            a.mean_evidence_recall = ac.evidence_recall / d;
            a.mean_answer_reciprocal_rank = ac.rr / d;
        }
    }
    for (size_t i = 0; i < out.prefix_controls.size(); ++i) {
        PrefixControlAgg & pa = out.prefix_controls[i];
        const Acc & ac = prefix_accs[i];
        if (pa.tasks_defined > 0) {
            pa.metrics_defined = true;
            const double d = static_cast<double>(pa.tasks_defined);
            pa.retrieval_accuracy = ac.accuracy / d;
            pa.evidence_recall = ac.evidence_recall / d;
            pa.evidence_attention_preservation = ac.preservation / d;
            pa.mean_topk_overlap = ac.topk_overlap / d;
            pa.mean_topk_evidence_recall = ac.topk_evidence_recall / d;
            pa.mean_topk_answer_hit_rate = ac.topk_answer_hit / d;
            pa.mean_kl_like_proxy = ac.kl / d;
            pa.max_kl_like_proxy = ac.max_kl;
        }
    }
    return out;
}

// -----------------------------------------------------------------------------
// JSON serialization
// -----------------------------------------------------------------------------

void append_policy_agg_json(std::ostringstream & os,
                            const lce::PolicyAggregate & p) {
    os << "{\"policy_id\":" << jstr(p.policy_id)
       << ",\"policy_kind\":" << jstr(lce::policy_kind_name(p.policy_kind))
       << ",\"is_control\":" << jbool(p.is_control)
       << ",\"is_matched_control\":" << jbool(p.is_matched_control)
       << ",\"matched_policy_id\":" << jstr(p.matched_policy_id)
       << ",\"metrics_defined\":" << jbool(p.metrics_defined)
       << ",\"tasks_total\":" << p.tasks_total
       << ",\"tasks_defined\":" << p.tasks_defined
       << ",\"tasks_nodata\":" << p.tasks_nodata
       << ",\"tasks_rejected\":" << p.tasks_rejected
       << ",\"retrieval_accuracy\":" << jdouble(p.retrieval_accuracy)
       << ",\"evidence_recall\":" << jdouble(p.evidence_recall)
       << ",\"evidence_attention_preservation\":"
       << jdouble(p.evidence_attention_preservation)
       << ",\"min_evidence_attention_preservation\":"
       << jdouble(p.min_evidence_attention_preservation)
       << ",\"answer_reciprocal_rank\":"
       << jdouble(p.answer_reciprocal_rank)
       << ",\"mean_retained_fraction\":"
       << jdouble(p.mean_retained_fraction)
       << ",\"bytes_defined\":" << jbool(p.bytes_defined)
       << ",\"total_raw_bytes\":" << ju64(p.total_raw_bytes)
       << ",\"total_encoded_bytes\":" << ju64(p.total_encoded_bytes)
       << ",\"overall_compression_ratio\":"
       << jdouble(p.overall_compression_ratio)
       << ",\"mean_compression_ratio\":"
       << jdouble(p.mean_compression_ratio)
       << ",\"by_depth\":[";
    for (size_t i = 0; i < p.by_depth.size(); ++i) {
        const lce::DepthBucketMetrics & b = p.by_depth[i];
        if (i > 0) {
            os << ",";
        }
        os << "{\"depth\":" << jdouble(b.depth)
           << ",\"tasks\":" << b.tasks
           << ",\"retrieval_accuracy\":" << jdouble(b.retrieval_accuracy)
           << ",\"evidence_recall\":" << jdouble(b.evidence_recall)
           << ",\"evidence_attention_preservation\":"
           << jdouble(b.evidence_attention_preservation) << "}";
    }
    os << "],\"by_length\":[";
    for (size_t i = 0; i < p.by_length.size(); ++i) {
        const lce::LengthBucketMetrics & b = p.by_length[i];
        if (i > 0) {
            os << ",";
        }
        os << "{\"context_length\":" << b.context_length
           << ",\"tasks\":" << b.tasks
           << ",\"retrieval_accuracy\":" << jdouble(b.retrieval_accuracy)
           << ",\"evidence_recall\":" << jdouble(b.evidence_recall)
           << ",\"evidence_attention_preservation\":"
           << jdouble(b.evidence_attention_preservation) << "}";
    }
    os << "]}";
}

void append_supp_policy_json(std::ostringstream & os,
                             const SuppPolicyAgg & a) {
    os << "{\"policy_id\":" << jstr(a.policy_id)
       << ",\"policy_kind\":" << jstr(a.policy_kind)
       << ",\"is_control\":" << jbool(a.is_control)
       << ",\"is_matched_control\":" << jbool(a.is_matched_control)
       << ",\"matched_policy_id\":" << jstr(a.matched_policy_id)
       << ",\"metrics_defined\":" << jbool(a.metrics_defined)
       << ",\"tasks_total\":" << a.tasks_total
       << ",\"tasks_defined\":" << a.tasks_defined
       << ",\"tasks_nodata\":" << a.tasks_nodata
       << ",\"tasks_rejected\":" << a.tasks_rejected
       << ",\"top_k_definition\":\"set-overlap over reference top-k vs "
          "compressed retained top-k; ties by ascending original token index\""
       << ",\"mean_topk_overlap\":" << jdouble(a.mean_topk_overlap)
       << ",\"mean_topk_evidence_recall\":"
       << jdouble(a.mean_topk_evidence_recall)
       << ",\"mean_topk_answer_hit_rate\":"
       << jdouble(a.mean_topk_answer_hit_rate)
       << ",\"mean_kl_like_proxy\":" << jdouble(a.mean_kl_like_proxy)
       << ",\"max_kl_like_proxy\":" << jdouble(a.max_kl_like_proxy)
       << ",\"mean_evidence_attention_preservation\":"
       << jdouble(a.mean_evidence_attention_preservation)
       << ",\"mean_evidence_recall\":" << jdouble(a.mean_evidence_recall)
       << ",\"mean_answer_reciprocal_rank\":"
       << jdouble(a.mean_answer_reciprocal_rank) << "}";
}

void append_prefix_control_json(std::ostringstream & os,
                                const PrefixControlAgg & a) {
    os << "{\"policy_id\":" << jstr(a.policy_id)
       << ",\"metrics_defined\":" << jbool(a.metrics_defined)
       << ",\"tasks_total\":" << a.tasks_total
       << ",\"tasks_defined\":" << a.tasks_defined
       << ",\"tasks_nodata\":" << a.tasks_nodata
       << ",\"retrieval_accuracy\":" << jdouble(a.retrieval_accuracy)
       << ",\"evidence_recall\":" << jdouble(a.evidence_recall)
       << ",\"evidence_attention_preservation\":"
       << jdouble(a.evidence_attention_preservation)
       << ",\"mean_topk_overlap\":" << jdouble(a.mean_topk_overlap)
       << ",\"mean_topk_evidence_recall\":"
       << jdouble(a.mean_topk_evidence_recall)
       << ",\"mean_topk_answer_hit_rate\":"
       << jdouble(a.mean_topk_answer_hit_rate)
       << ",\"mean_kl_like_proxy\":" << jdouble(a.mean_kl_like_proxy)
       << ",\"max_kl_like_proxy\":" << jdouble(a.max_kl_like_proxy) << "}";
}

void append_supp_row_json(std::ostringstream & os, const SuppRow & r) {
    os << "{\"task_id\":" << jstr(r.task_id)
       << ",\"policy_id\":" << jstr(r.policy_id)
       << ",\"policy_kind\":" << jstr(r.policy_kind)
       << ",\"is_matched_control\":" << jbool(r.is_matched_control)
       << ",\"matched_policy_id\":" << jstr(r.matched_policy_id)
       << ",\"status\":" << jstr(r.status_token)
       << ",\"metrics_defined\":" << jbool(r.metrics_defined)
       << ",\"topk_overlap\":" << jdouble(r.m.topk_overlap)
       << ",\"topk_evidence_recall\":"
       << jdouble(r.m.topk_evidence_recall)
       << ",\"topk_answer_hit\":" << jbool(r.m.topk_answer_hit)
       << ",\"kl_like_proxy\":" << jdouble(r.m.kl_like_proxy)
       << ",\"evidence_attention_preservation\":"
       << jdouble(r.m.evidence_attention_preservation) << "}";
}

void append_cross_check_json(std::ostringstream & os,
                             const CrossCheck & xc) {
    os << "{\"r252_rows_cross_checked\":" << xc.rows_checked
       << ",\"cross_check_mismatches\":" << xc.mismatches
       << ",\"first_mismatch\":" << jstr(xc.first_mismatch)
       << ",\"nodata_status_rows\":" << xc.codec_status_nodata
       << ",\"red_status_rows\":" << xc.codec_status_red
       << ",\"codec_callback_outputs_checked\":"
       << xc.callback_outputs_checked
       << ",\"codec_callback_contract_violations\":"
       << xc.callback_contract_violations
       << ",\"first_contract_violation\":"
       << jstr(xc.first_contract_violation) << "}";
}

void append_status_counts_json(std::ostringstream & os,
                               const lce::EvalReport & report) {
    uint64_t observed = 0, nodata = 0, red = 0;
    for (const lce::TaskPolicyResult & r : report.task_results) {
        if (r.status.code == lce::StatusCode::Ok) {
            ++observed;
        } else if (r.status.code == lce::StatusCode::NoData) {
            ++nodata;
        } else {
            ++red;
        }
    }
    os << "{\"rows_total\":" << report.task_results.size()
       << ",\"rows_observed\":" << observed << ",\"rows_nodata\":" << nodata
       << ",\"rows_red\":" << red << "}";
}

void append_eval_report_json(std::ostringstream & os,
                             const lce::EvalReport & report,
                             const SupplementEval & supp, uint32_t top_k,
                             const std::string & label,
                             const std::vector<std::string> & skipped_slots) {
    os << "{\"label\":" << jstr(label)
       << ",\"status\":" << jstr(report.status.token())
       << ",\"synthetic\":" << jbool(report.synthetic)
       << ",\"provenance_label\":" << jstr(report.provenance_label)
       << ",\"module_version\":" << jstr(report.module_version)
       << ",\"execution_class\":" << jstr(report.execution_class)
       << ",\"scope\":" << jstr(report.scope)
       << ",\"answer_probability_threshold\":"
       << jdouble(report.answer_probability_threshold)
       << ",\"min_reference_evidence_mass\":"
       << jdouble(report.min_reference_evidence_mass)
       << ",\"min_reference_evidence_lift\":"
       << jdouble(report.min_reference_evidence_lift)
       << ",\"matched_truncation_enabled\":"
       << jbool(report.matched_truncation_enabled)
       << ",\"matched_truncation_side\":"
       << jstr(lce::truncation_side_name(report.matched_truncation_side))
       << ",\"top_k\":" << top_k
       << ",\"kl_like_proxy_definition\":"
       << jstr("forward KL sum_i p_ref(i)*ln(p_ref(i)/max(q_comp_mapped(i),1e-12)); "
               "q_comp_mapped(i)=0 for evicted token i; natural log (nats)")
       << ",\"tasks_sha256\":" << jstr(report.tasks_sha256)
       << ",\"r252_report_seal_valid\":"
       << jbool(lce::verify_report_seal(report))
       << ",\"r252_report_sha256\":" << jstr(report.receipt_sha256)
       << ",\"r252_report_canonical_json\":" << jstr(report.receipt_json)
       << ",\"r252_status_counts\":";
    append_status_counts_json(os, report);
    os << ",\"policies\":[";
    for (size_t i = 0; i < report.policies.size(); ++i) {
        if (i > 0) {
            os << ",";
        }
        append_policy_agg_json(os, report.policies[i]);
    }
    os << "],\"supplemental_policy_metrics\":[";
    for (size_t i = 0; i < supp.aggregates.size(); ++i) {
        if (i > 0) {
            os << ",";
        }
        append_supp_policy_json(os, supp.aggregates[i]);
    }
    os << "],\"supplemental_prefix_matched_truncation\":{"
       << "\"definition\":\"equal-bytes prefix truncation computed "
          "supplementally at keep=floor(primary_encoded_bytes/"
          "raw_token_bytes); R252 matched_truncation:* rows use the "
          "configured side keep_suffix\",\"controls\":[";
    for (size_t i = 0; i < supp.prefix_controls.size(); ++i) {
        if (i > 0) {
            os << ",";
        }
        append_prefix_control_json(os, supp.prefix_controls[i]);
    }
    os << "]}";
    os << ",\"supplemental_task_results\":[";
    for (size_t i = 0; i < supp.rows.size(); ++i) {
        if (i > 0) {
            os << ",";
        }
        append_supp_row_json(os, supp.rows[i]);
    }
    os << "],\"cross_checks\":";
    append_cross_check_json(os, supp.cross_check);
    os << ",\"skipped_captured_slots\":[";
    for (size_t i = 0; i < skipped_slots.size(); ++i) {
        if (i > 0) {
            os << ",";
        }
        os << jstr(skipped_slots[i]);
    }
    os << "]}";
}

void append_policy_list_json(std::ostringstream & os,
                             const lce::EvalRequest & req) {
    os << "[";
    for (size_t i = 0; i < req.policies.size(); ++i) {
        if (i > 0) {
            os << ",";
        }
        const lce::Policy & p = req.policies[i];
        os << "{\"id\":" << jstr(p.id)
           << ",\"kind\":" << jstr(lce::policy_kind_name(p.kind))
           << ",\"is_control\":" << jbool(lce::is_control_policy_kind(p.kind))
           << "}";
    }
    os << "]";
}

struct CliOptions {
    std::string out;
    std::string capture = "/tmp/opencode/r214/capture/kv_extract.bin";
    bool synthetic_only = false;
    uint32_t max_slots = 6;
    uint32_t top_k = 4;
};

void usage(const char * argv0) {
    std::fprintf(stderr,
                 "Usage: %s --out PATH [--capture PATH] [--synthetic-only] "
                 "[--max-slots N] [--top-k N]\n",
                 argv0);
}

bool parse_u32(const char * s, uint32_t & out) {
    if (s == nullptr || *s == '\0') {
        return false;
    }
    char * end = nullptr;
    unsigned long long v = std::strtoull(s, &end, 10);
    if (end == s || *end != '\0' || v > 0xffffffffULL) {
        return false;
    }
    out = static_cast<uint32_t>(v);
    return true;
}

int run(const CliOptions & opt) {
    if (opt.out.empty()) {
        std::fprintf(stderr, "NODATA:missing-output-path\n");
        return 3;
    }

    std::vector<CodecRegistryEntry> registry = build_codec_registry();

    // Build request policies: lossless control first, then completed codec
    // adapters in deterministic registry order. Matched truncation controls are
    // created automatically by R252 at equal encoded bytes for every
    // non-control policy.
    lce::EvalRequest base_request;
    base_request.policies.push_back(lce::make_lossless_policy("lossless_fp32"));
    for (const CodecRegistryEntry & e : registry) {
        base_request.policies.push_back(e.policy);
    }
    base_request.answer_probability_threshold = 0.25;
    base_request.min_reference_evidence_mass = 1.0e-6;
    base_request.min_reference_evidence_lift = 1.0;
    base_request.include_matched_truncation = true;
    base_request.matched_truncation_side =
        lce::TruncationSide::KeepSuffix;

    // Synthetic suite 1: main geometry key_dim=8, varied lengths/depths,
    // including non-power-of-two lengths and non-block-size-aligned lengths.
    std::vector<uint32_t> syn_lengths = {64, 96, 128, 257};
    std::vector<double> syn_depths = {0.0, 0.25, 0.5, 0.75, 1.0};
    std::vector<uint32_t> syn_entities = {0, 1};
    std::vector<uint32_t> syn_paraphrases = {0};
    lce::SuiteResult main_suite =
        make_suite(8, syn_lengths, syn_depths, syn_entities, syn_paraphrases,
                   kR302Seed);
    if (!main_suite.status.ok()) {
        std::fprintf(stderr, "RED:main-synthetic-suite-failed:%s\n",
                     main_suite.status.token().c_str());
        return 2;
    }
    // Synthetic suite 2 (geometry): non-power-of-two key_dim=12, exercising
    // codec non-pow2 row width / block-size handling and typed failures.
    std::vector<uint32_t> geom_lengths = {64, 96, 128};
    std::vector<double> geom_depths = {0.0, 0.5, 1.0};
    std::vector<uint32_t> geom_entities = {0};
    lce::SuiteResult geom_suite =
        make_suite(12, geom_lengths, geom_depths, geom_entities,
                   syn_paraphrases, kR302Seed);
    if (!geom_suite.status.ok()) {
        std::fprintf(stderr, "RED:geometry-synthetic-suite-failed:%s\n",
                     geom_suite.status.token().c_str());
        return 2;
    }
    // R252 generated task ids do not include key_dim; disambiguate the
    // non-power-of-two geometry suite while keeping the R252 task content.
    for (lce::ContextTask & t : geom_suite.tasks) {
        t.task_id = "geom_keydim12:" + t.task_id;
    }
    lce::EvalRequest synthetic_request = base_request;
    synthetic_request.tasks = main_suite.tasks;
    synthetic_request.tasks.insert(synthetic_request.tasks.end(),
                                   geom_suite.tasks.begin(),
                                   geom_suite.tasks.end());
    const size_t synthetic_task_count = synthetic_request.tasks.size();
    const size_t synthetic_main_count = main_suite.tasks.size();
    const size_t synthetic_geom_count = geom_suite.tasks.size();

    lce::EvalReport synthetic_report =
        lce::evaluate_long_context(synthetic_request);
    if (!lce::verify_report_seal(synthetic_report)) {
        std::fprintf(stderr, "RED:synthetic-r252-report-seal-invalid\n");
        return 2;
    }
    SupplementEval synthetic_supp = evaluate_supplemental(
        synthetic_request, synthetic_report, opt.top_k);

    // Optional read-only R214 captured KV evaluation.
    CapturedTaskSet captured =
        build_captured_tasks(opt.capture, opt.max_slots, opt.synthetic_only);
    lce::EvalReport captured_report;
    SupplementEval captured_supp;
    bool have_captured_report = false;
    if (captured.status.ok() && !captured.tasks.empty()) {
        lce::EvalRequest captured_request = base_request;
        captured_request.tasks = captured.tasks;
        captured_report = lce::evaluate_long_context(captured_request);
        if (!lce::verify_report_seal(captured_report)) {
            std::fprintf(stderr, "RED:captured-r252-report-seal-invalid\n");
            return 2;
        }
        captured_supp = evaluate_supplemental(captured_request, captured_report,
                                              opt.top_k);
        have_captured_report = true;
    }

    // Serialize raw deterministic summary. The outer script adds provenance and
    // seals with payload_sha256; no wall-clock timestamps are included here.
    std::ostringstream os;
    os << "{\"module\":\"r302-kv-long-context-eval\""
       << ",\"execution_class\":" << jstr(lce::execution_class())
       << ",\"scope\":" << jstr(lce::scope_note())
       << ",\"r252_module_version\":" << jstr(lce::module_version())
       << ",\"config\":{"
       << "\"seed_hex\":" << jstr([&] {
              char buf[32];
              std::snprintf(buf, sizeof(buf), "%016llx",
                            static_cast<unsigned long long>(kR302Seed));
              return std::string(buf);
          }())
       << ",\"answer_probability_threshold\":0.25"
       << ",\"min_reference_evidence_mass\":1e-06"
       << ",\"min_reference_evidence_lift\":1.0"
       << ",\"matched_truncation_side\":\"keep_suffix\""
       << ",\"top_k\":" << opt.top_k
       << ",\"kl_probability_floor\":" << jdouble(kProbabilityFloor)
       << ",\"synthetic_main_suite\":{\"key_dim\":8,\"lengths\":[64,96,128,257],"
          "\"depths\":[0,0.25,0.5,0.75,1],\"entities\":[0,1],"
          "\"paraphrases\":[0],\"tasks\":"
       << synthetic_main_count << "}"
       << ",\"synthetic_geometry_suite\":{\"key_dim\":12,\"lengths\":[64,96,128],"
          "\"depths\":[0,0.5,1],\"entities\":[0],\"paraphrases\":[0],"
          "\"tasks\":"
       << synthetic_geom_count << "}"
       << ",\"captured_task_policy\":\"read-only R214 KVEX0001 slots; "
          "answer cell and 3-cell evidence planted synthetically; query "
          "derived from captured answer-row key targeting logit 8.0\""
       << ",\"captured_max_slots\":" << opt.max_slots
       << ",\"codec_wire_policy\":\"K and V encoded independently per task; "
          "encoded_bytes = K wire bytes + V wire bytes\""
       << "}";
    os << ",\"registry\":[";
    for (size_t i = 0; i < registry.size(); ++i) {
        if (i > 0) {
            os << ",";
        }
        os << "{\"id\":" << jstr(registry[i].id)
           << ",\"family\":" << jstr(registry[i].family)
           << ",\"description\":" << jstr(registry[i].description) << "}";
    }
    os << "]";
    os << ",\"policies\":";
    append_policy_list_json(os, synthetic_request);
    os << ",\"synthetic_evaluation\":";
    append_eval_report_json(os, synthetic_report, synthetic_supp, opt.top_k,
                            "SYNTHETIC", {});
    os << ",\"captured_evaluation\":{";
    os << "\"capture\":{\"path\":" << jstr(opt.capture)
       << ",\"status\":" << jstr(captured.capture_status)
       << ",\"synthetic_only\":" << jbool(opt.synthetic_only);
    if (captured.capture.status.ok()) {
        const kvae::CapturedKvBundle & b = captured.capture.bundle;
        os << ",\"file_bytes\":" << ju64(b.file_bytes)
           << ",\"sha256\":" << jstr(b.sha256)
           << ",\"slots\":" << b.slots << ",\"cells\":" << b.cells
           << ",\"n_head_kv\":" << b.n_head_kv
           << ",\"head_dim\":" << b.head_dim
           << ",\"v_trans\":" << b.v_trans;
    }
    os << "},\"status\":" << jstr(captured.status.token())
       << ",\"tasks_total\":" << captured.tasks.size()
       << ",\"skipped_slots\":[";
    for (size_t i = 0; i < captured.skipped_slots.size(); ++i) {
        if (i > 0) {
            os << ",";
        }
        os << jstr(captured.skipped_slots[i]);
    }
    os << "]";
    if (have_captured_report) {
        os << ",\"evaluation\":";
        append_eval_report_json(os, captured_report, captured_supp, opt.top_k,
                                "OBSERVED-CAPTURED",
                                captured.skipped_slots);
    }
    os << "}";
    os << "}";

    // Summary lines to stdout for operator visibility.
    std::ofstream f(opt.out, std::ios::binary | std::ios::trunc);
    if (!f) {
        std::fprintf(stderr, "NODATA:output-unwritable:%s\n",
                     opt.out.c_str());
        return 4;
    }
    f << os.str() << "\n";
    f.close();
    if (!f) {
        std::fprintf(stderr, "NODATA:output-write-failed:%s\n",
                     opt.out.c_str());
        return 4;
    }

    auto count_status = [](const lce::EvalReport & r, lce::StatusCode c) {
        uint64_t n = 0;
        for (const lce::TaskPolicyResult & row : r.task_results) {
            if (row.status.code == c) {
                ++n;
            }
        }
        return n;
    };

    std::printf("R302_SYNTHETIC_STATUS=%s\n",
                synthetic_report.status.token().c_str());
    std::printf("R302_SYNTHETIC_TASKS=%zu\n", synthetic_task_count);
    std::printf("R302_SYNTHETIC_ROWS=%zu OBSERVED=%llu NODATA=%llu RED=%llu\n",
                synthetic_report.task_results.size(),
                static_cast<unsigned long long>(
                    count_status(synthetic_report, lce::StatusCode::Ok)),
                static_cast<unsigned long long>(
                    count_status(synthetic_report, lce::StatusCode::NoData)),
                static_cast<unsigned long long>(
                    count_status(synthetic_report, lce::StatusCode::Rejected)));
    std::printf("R302_SYNTHETIC_R252_SEAL=%s sha256=%s\n",
                lce::verify_report_seal(synthetic_report) ? "VALID" : "INVALID",
                synthetic_report.receipt_sha256.c_str());
    std::printf("R302_SYNTHETIC_CROSSCHECK rows=%llu mismatches=%llu "
                "callback_violations=%llu\n",
                static_cast<unsigned long long>(
                    synthetic_supp.cross_check.rows_checked),
                static_cast<unsigned long long>(
                    synthetic_supp.cross_check.mismatches),
                static_cast<unsigned long long>(
                    synthetic_supp.cross_check.callback_contract_violations));
    std::printf("R302_CAPTURED_STATUS=%s TASKS=%zu\n",
                captured.status.token().c_str(), captured.tasks.size());
    if (have_captured_report) {
        std::printf("R302_CAPTURED_ROWS=%zu OBSERVED=%llu NODATA=%llu RED=%llu\n",
                    captured_report.task_results.size(),
                    static_cast<unsigned long long>(count_status(
                        captured_report, lce::StatusCode::Ok)),
                    static_cast<unsigned long long>(count_status(
                        captured_report, lce::StatusCode::NoData)),
                    static_cast<unsigned long long>(count_status(
                        captured_report, lce::StatusCode::Rejected)));
        std::printf("R302_CAPTURED_CROSSCHECK rows=%llu mismatches=%llu "
                    "callback_violations=%llu\n",
                    static_cast<unsigned long long>(
                        captured_supp.cross_check.rows_checked),
                    static_cast<unsigned long long>(
                        captured_supp.cross_check.mismatches),
                    static_cast<unsigned long long>(
                        captured_supp.cross_check.callback_contract_violations));
    }
    std::printf("R302_RAW_OUT=%s\n", opt.out.c_str());
    return 0;
}

} // namespace

int main(int argc, char ** argv) {
    CliOptions opt;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--out") {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "NODATA:invalid-arg:--out\n");
                return 3;
            }
            opt.out = argv[++i];
        } else if (arg == "--capture") {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "NODATA:invalid-arg:--capture\n");
                return 3;
            }
            opt.capture = argv[++i];
        } else if (arg == "--synthetic-only") {
            opt.synthetic_only = true;
        } else if (arg == "--max-slots") {
            if (i + 1 >= argc || !parse_u32(argv[i + 1], opt.max_slots) ||
                opt.max_slots == 0) {
                std::fprintf(stderr, "NODATA:invalid-arg:--max-slots\n");
                return 3;
            }
            ++i;
        } else if (arg == "--top-k") {
            if (i + 1 >= argc || !parse_u32(argv[i + 1], opt.top_k) ||
                opt.top_k == 0) {
                std::fprintf(stderr, "NODATA:invalid-arg:--top-k\n");
                return 3;
            }
            ++i;
        } else if (arg == "-h" || arg == "--help") {
            usage(argv[0]);
            return 0;
        } else {
            std::fprintf(stderr, "NODATA:invalid-arg:%s\n", arg.c_str());
            return 3;
        }
    }
    return run(opt);
}
