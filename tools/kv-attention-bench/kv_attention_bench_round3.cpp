// R348 round-3 sealed attention-output Pareto benchmark of completed KV
// codecs on R214 captured KV and seeded synthetic fixtures, using the R240
// full attention-output evaluator.
//
// It is a NEW tool (the R279/R286 tool is left untouched). The registry keeps
// every R279 and R286 codec id/config unchanged and adds the newest completed
// codecs:
//   * kv_calibrated_hybrid (KVCH, R289) - calibrated transform + inner
//     KVMP/KVRE + optional outlier split. The public API has no encode without
//     a trained model, so the adapter trains per K/V attention block on that
//     exact block (in-sample calibration) with a bounded documented grid.
//   * kv_rvq_codec (RVQ, R290) - residual vector quantization with codebooks
//     trained inside encode on the block and carried in the wire. Two bounded
//     configs are measured so the codebook overhead is visible; the codec's
//     exact raw fallback is reported honestly when it fires.
//
// Classical deterministic CPU only (C++17 standard library + cyber_llama
// codec modules). No quantum/GPU/live-model-quality claim. Raw KV and query
// tensors are never serialized into the output; only hashes, shapes,
// aggregate metrics, wire-byte counts, adapter counters, Pareto/dominance and
// provenance are emitted. Fixtures and queries are seeded deterministically
// and documented.
//
// Build (private scratch, no shared build):
//   g++ -std=c++17 -O2 -Wall -Wextra -Werror -Iinclude
//       tools/kv-attention-bench/kv_attention_bench_round3.cpp
//       src/cyber/kv_attention_eval.cpp
//       src/cyber/kv_quant_ladder.cpp
//       src/cyber/kv_rot_entropy_codec.cpp
//       src/cyber/kv_error_compensation.cpp
//       src/cyber/spectral_tensor_kv.cpp
//       src/cyber/shard_kv.cpp
//       src/cyber/kv_lattice_codec.cpp
//       src/cyber/kv_pq_codec.cpp
//       src/cyber/kv_dictionary_codec.cpp
//       src/cyber/kv_tensor_train_codec.cpp
//       src/cyber/kv_autoencoder.cpp
//       src/cyber/kv_outlier_codec.cpp
//       src/cyber/kv_compression_stack.cpp
//       src/cyber/kv_entropy_codec.cpp
//       src/cyber/kv_head_sharing.cpp
//       src/cyber/spectral_kernels.cpp
//       src/cyber/kv_mixed_precision_codec.cpp
//       src/cyber/kv_fp8_codec.cpp
//       src/cyber/sptk_codec.cpp
//       src/cyber/kv_lloyd_max_codec.cpp
//       src/cyber/kv_calibrated_hybrid.cpp
//       src/cyber/kv_rotation_calibrator.cpp
//       src/cyber/kv_rvq_codec.cpp
//       -o /tmp/opencode/r348/bin/kv_attention_bench_round3

#include "cyber_llama/kv_attention_eval.hpp"
#include "cyber_llama/kv_autoencoder.hpp"
#include "cyber_llama/kv_calibrated_hybrid.hpp"
#include "cyber_llama/kv_compression_stack.hpp"
#include "cyber_llama/kv_dictionary_codec.hpp"
#include "cyber_llama/kv_error_compensation.hpp"
#include "cyber_llama/kv_fp8_codec.hpp"
#include "cyber_llama/kv_lattice_codec.hpp"
#include "cyber_llama/kv_lloyd_max_codec.hpp"
#include "cyber_llama/kv_mixed_precision_codec.hpp"
#include "cyber_llama/kv_outlier_codec.hpp"
#include "cyber_llama/kv_pq_codec.hpp"
#include "cyber_llama/kv_quant_ladder.hpp"
#include "cyber_llama/kv_rotation_calibrator.hpp"
#include "cyber_llama/kv_rot_entropy_codec.hpp"
#include "cyber_llama/kv_rvq_codec.hpp"
#include "cyber_llama/kv_tensor_train_codec.hpp"
#include "cyber_llama/shard_kv.hpp"
#include "cyber_llama/spectral_tensor_kv.hpp"
#include "cyber_llama/sptk_codec.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <iostream>
#include <map>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

namespace kvae = cyber_llama::kvae;
namespace kvquant = cyber_llama::kvquant;
namespace kvrotent = cyber_llama::kvrotent;
namespace kvec = cyber_llama::kvec;
namespace astr = cyber_llama::astr;
namespace shardkv = cyber_llama::shardkv;
namespace kvlattice = cyber_llama::kvlattice;
namespace kvpq = cyber_llama::kvpq;
namespace kvdict = cyber_llama::kvdict;
namespace kvtensor = cyber_llama::kvtensor;
namespace kvae_ns = cyber_llama::kv_autoencoder;
namespace kvoutlier = cyber_llama::kvoutlier;
namespace kvstack = cyber_llama::kvstack;
namespace kvmp = cyber_llama::kvmp;
namespace kvfp8 = cyber_llama::kvfp8;
namespace sptk = cyber_llama::sptk;
namespace kvlloyd = cyber_llama::kvlloyd;
namespace kvch = cyber_llama::kvch;
namespace kvrvq = cyber_llama::kvrvq;
namespace kvrot = cyber_llama::kvrot;

namespace {

// Deterministic per-codec aggregate counters for the NEW round-3 adapters.
// They are sums over every K/V block encoded in the run (fixed order, single
// thread) and never contain raw tensor values.
struct CodecNotes {
    uint64_t calls = 0;
    uint64_t wire_bytes = 0;
    uint64_t raw_bytes = 0;
    uint64_t raw_fallbacks = 0;
    uint64_t lossless_wires = 0;
    uint64_t calibrated_transforms = 0;
    uint64_t outliers = 0;
    uint64_t kvmp_inner = 0;
    uint64_t kvre_inner = 0;
    uint64_t codebook_bytes = 0;
    uint64_t code_bytes = 0;
    uint64_t scale_bytes = 0;
    uint64_t row_tag_bytes = 0;
    uint64_t raw_row_bytes = 0;
    uint64_t adaptive_truncated_rows = 0;
    std::map<std::string, uint64_t> transform_kinds;
};

std::map<std::string, CodecNotes> & codec_notes() {
    static std::map<std::string, CodecNotes> notes;
    return notes;
}

constexpr uint64_t kSyntheticSeed0 = 0x5232343053564E31ULL;
constexpr uint64_t kSyntheticSeed1 = 0x5232343053564E32ULL;
constexpr uint64_t kSyntheticSeed2 = 0x5232343053564E33ULL;
constexpr uint64_t kCapturedQuerySeed = 0x5232343051564531ULL; // R240 "R240QVE1"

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

kvae::Status status_from_reason(const std::string & reason) {
    if (reason == "OK") {
        return kvae::make_ok();
    }
    if (reason.rfind("NODATA:", 0) == 0) {
        return kvae::make_nodata(reason.substr(7));
    }
    if (reason.rfind("RED:", 0) == 0) {
        return kvae::make_rejected(reason.substr(4));
    }
    return kvae::make_nodata(reason.empty() ? "unknown-codec-status"
                                            : reason);
}

kvae::Status status_from_reason(const char * reason) {
    return status_from_reason(reason == nullptr ? std::string("unknown-codec-status")
                                                : std::string(reason));
}

using EncodeFn = std::function<kvae::Status(
        const float *, uint32_t, uint32_t, std::vector<uint8_t> &)>;
using DecodeFn = std::function<kvae::Status(
        const uint8_t *, size_t, uint32_t, uint32_t, std::vector<float> &)>;

kvae::AttentionCodecEntry make_entry(const std::string & id,
                                     const std::string & family,
                                     const std::string & description,
                                     EncodeFn encode, DecodeFn decode,
                                     bool synthetic_baseline = false) {
    kvae::AttentionCodecEntry e;
    e.id = id;
    e.family = family;
    e.description = description;
    e.lossless_control = false;
    e.synthetic_baseline = synthetic_baseline;
    e.callback = [encode, decode](const float * keys, const float * values,
                                  uint32_t tokens, uint32_t dim) {
        kvae::CodecOutput out;
        const size_t n = size_t(tokens) * size_t(dim);
        out.keys.resize(n);
        out.values.resize(n);
        auto run_one = [&](const float * src, std::vector<float> & dst) {
            std::vector<uint8_t> wire;
            kvae::Status es = encode(src, tokens, dim, wire);
            if (!es.ok()) {
                return es;
            }
            if (wire.empty()) {
                return kvae::make_nodata("codec-empty-wire");
            }
            std::vector<float> dec;
            kvae::Status ds =
                decode(wire.data(), wire.size(), tokens, dim, dec);
            if (!ds.ok()) {
                return ds;
            }
            if (dec.size() != n) {
                return kvae::make_rejected("codec-decode-size-mismatch");
            }
            dst = std::move(dec);
            out.encoded_bytes += uint64_t(wire.size());
            return kvae::make_ok();
        };
        kvae::Status ks = run_one(keys, out.keys);
        if (!ks.ok()) {
            out.status = ks;
            return out;
        }
        kvae::Status vs = run_one(values, out.values);
        out.status = vs;
        return out;
    };
    return e;
}

void add_or_die(kvae::AttentionCodecRegistry & reg,
                const kvae::AttentionCodecEntry & e) {
    const kvae::Status s = reg.add(e);
    if (!s.ok()) {
        std::fprintf(stderr, "RED:registry-add-failed:%s:%s\n", e.id.c_str(),
                     s.token().c_str());
        std::exit(1);
    }
}

void register_codecs(kvae::AttentionCodecRegistry & reg) {
    reg = kvae::make_control_codec_set();

    // 1/2: KVQL rotation ladder (8-bit and 4-bit).
    auto add_kvql = [&](const std::string & id, uint8_t bits) {
        std::ostringstream desc;
        desc << "kv_quant_ladder KVQL block_size=32 bits=" << int(bits)
             << " symmetric rotate=true";
        EncodeFn enc = [bits](const float * data, uint32_t tokens,
                              uint32_t dim, std::vector<uint8_t> & wire) {
            kvquant::KvQuantConfig c;
            c.block_size = 32;
            c.bits = bits;
            c.mode = kvquant::KvQuantMode::Symmetric;
            c.rotate = true;
            c.lossless_raw = false;
            kvquant::KvQuantStats st;
            const kvquant::KvQuantStatus rc = kvquant::kv_quant_encode(
                    data, size_t(tokens) * size_t(dim), c, wire, &st);
            if (rc != kvquant::KvQuantStatus::Ok) {
                return status_from_reason(
                        kvquant::kv_quant_status_reason(rc));
            }
            return kvae::make_ok();
        };
        DecodeFn dec = [](const uint8_t * wire, size_t len, uint32_t tokens,
                          uint32_t dim, std::vector<float> & out) {
            kvquant::KvQuantStats st;
            const kvquant::KvQuantStatus rc =
                    kvquant::kv_quant_decode(wire, len, out, &st);
            if (rc != kvquant::KvQuantStatus::Ok) {
                return status_from_reason(
                        kvquant::kv_quant_status_reason(rc));
            }
            if (out.size() != size_t(tokens) * size_t(dim)) {
                return kvae::make_rejected("kvql-decode-size-mismatch");
            }
            return kvae::make_ok();
        };
        add_or_die(reg, make_entry(id, "kv_quant_ladder", desc.str(),
                                   enc, dec));
    };
    add_kvql("kvql_8b_rot", 8);
    add_kvql("kvql_4b_rot", 4);

    // 3/4: rotation + entropy codec.
    auto add_kvrot = [&](const std::string & id, uint8_t bits) {
        std::ostringstream desc;
        desc << "kv_rot_entropy_codec KVRE block_size=32 bits=" << int(bits)
             << " symmetric fixed rotate=true entropy/outlier allowed";
        EncodeFn enc = [bits](const float * data, uint32_t tokens,
                              uint32_t dim, std::vector<uint8_t> & wire) {
            kvrotent::KvRotConfig c;
            c.block_size = 32;
            c.quant_mode = kvrotent::KvRotQuantMode::Symmetric;
            c.bit_mode = kvrotent::KvRotBitMode::Fixed;
            c.bits = bits;
            c.rotate = true;
            c.scale_format = kvrotent::KvRotScaleFormat::Auto;
            c.allow_entropy = true;
            c.allow_outlier_split = true;
            c.allow_raw_fallback = true;
            c.lossless_raw = false;
            kvrotent::KvRotStats st;
            const kvrotent::KvRotStatus rc = kvrotent::kv_rot_encode(
                    data, tokens, dim, c, wire, &st);
            if (rc != kvrotent::KvRotStatus::Ok) {
                return status_from_reason(
                        kvrotent::kv_rot_status_reason(rc));
            }
            return kvae::make_ok();
        };
        DecodeFn dec = [](const uint8_t * wire, size_t len, uint32_t tokens,
                          uint32_t dim, std::vector<float> & out) {
            uint32_t orows = 0;
            uint32_t owidth = 0;
            kvrotent::KvRotStats st;
            const kvrotent::KvRotStatus rc = kvrotent::kv_rot_decode(
                    wire, len, out, &orows, &owidth, &st);
            if (rc != kvrotent::KvRotStatus::Ok) {
                return status_from_reason(
                        kvrotent::kv_rot_status_reason(rc));
            }
            if (orows != tokens || owidth != dim ||
                out.size() != size_t(tokens) * size_t(dim)) {
                return kvae::make_rejected("kvrot-decode-shape-mismatch");
            }
            return kvae::make_ok();
        };
        add_or_die(reg, make_entry(id, "kv_rot_entropy_codec", desc.str(),
                                   enc, dec));
    };
    add_kvrot("kvrot_8b", 8);
    add_kvrot("kvrot_4b", 4);

    // 5/6: error-compensation (sigma-delta-like) codec.
    auto add_kvec = [&](const std::string & id, uint8_t bits) {
        std::ostringstream desc;
        desc << "kv_error_compensation KVEC block_size=32 bits=" << int(bits)
             << " gain=1 decay=1 auto_fallback=true";
        EncodeFn enc = [bits](const float * data, uint32_t tokens,
                              uint32_t dim, std::vector<uint8_t> & wire) {
            kvec::KvEcConfig c;
            c.block_size = 32;
            c.bits = bits;
            c.gain = 1.0f;
            c.decay = 1.0f;
            c.dither = false;
            c.lossless_raw = false;
            c.auto_fallback = true;
            c.integer_fast_path = true;
            kvec::KvEcStats st;
            const kvec::KvEcStatus rc = kvec::kv_ec_encode(
                    data, size_t(tokens) * size_t(dim), c, wire, &st);
            if (rc != kvec::KvEcStatus::Ok) {
                return status_from_reason(kvec::kv_ec_status_reason(rc));
            }
            return kvae::make_ok();
        };
        DecodeFn dec = [](const uint8_t * wire, size_t len, uint32_t tokens,
                          uint32_t dim, std::vector<float> & out) {
            kvec::KvEcStats st;
            const kvec::KvEcStatus rc =
                    kvec::kv_ec_decode(wire, len, out, &st);
            if (rc != kvec::KvEcStatus::Ok) {
                return status_from_reason(kvec::kv_ec_status_reason(rc));
            }
            if (out.size() != size_t(tokens) * size_t(dim)) {
                return kvae::make_rejected("kvec-decode-size-mismatch");
            }
            return kvae::make_ok();
        };
        add_or_die(reg, make_entry(id, "kv_error_compensation", desc.str(),
                                   enc, dec));
    };
    add_kvec("kvec_8b", 8);
    add_kvec("kvec_4b", 4);

    // 7: ASTR spectral-tensor low-rank + quantized residual.
    {
        EncodeFn enc = [](const float * data, uint32_t tokens, uint32_t dim,
                          std::vector<uint8_t> & wire) {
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
            astr::AstrStats st;
            const int32_t rc = astr::astr_kv_compress(
                    data, tokens, dim, nullptr, c, wire, &st);
            if (rc != 0) {
                return status_from_reason(astr::astr_status_reason(rc));
            }
            return kvae::make_ok();
        };
        DecodeFn dec = [](const uint8_t * wire, size_t len, uint32_t tokens,
                          uint32_t dim, std::vector<float> & out) {
            uint32_t ot = 0;
            uint32_t od = 0;
            astr::AstrStats st;
            const int32_t rc = astr::astr_kv_decompress(
                    wire, len, out, &ot, &od, &st);
            if (rc != 0) {
                return status_from_reason(astr::astr_status_reason(rc));
            }
            if (ot != tokens || od != dim ||
                out.size() != size_t(tokens) * size_t(dim)) {
                return kvae::make_rejected("astr-decode-shape-mismatch");
            }
            return kvae::make_ok();
        };
        add_or_die(reg, make_entry(
                "astr_rank8_e05", "spectral_tensor_kv",
                "ASTR spectral-tensor low-rank+residual max_rank=8 "
                "max_rel_error=0.05 lossless_fallback=true block_sizes={8,16,32,64}",
                enc, dec));
    }

    // 8: SHARD low-rank base + residual quantization.
    {
        EncodeFn enc = [](const float * data, uint32_t tokens, uint32_t dim,
                          std::vector<uint8_t> & wire) {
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
            c.allow_lossless_fallback = false;
            c.max_rel_error = 1.0;
            c.max_tokens = 65536;
            c.max_dim = 1024;
            c.max_elements = 1ull << 20;
            shardkv::ShardKvStats st;
            const shardkv::ShardKvStatus rc = shardkv::shard_kv_encode(
                    data, tokens, dim, nullptr, c, wire, &st);
            if (rc != shardkv::ShardKvStatus::Ok) {
                return status_from_reason(shardkv::shard_kv_status_reason(rc));
            }
            return kvae::make_ok();
        };
        DecodeFn dec = [](const uint8_t * wire, size_t len, uint32_t tokens,
                          uint32_t dim, std::vector<float> & out) {
            uint32_t ot = 0;
            uint32_t od = 0;
            shardkv::ShardKvStats st;
            const shardkv::ShardKvStatus rc = shardkv::shard_kv_decode(
                    wire, len, out, &ot, &od, &st);
            if (rc != shardkv::ShardKvStatus::Ok) {
                return status_from_reason(shardkv::shard_kv_status_reason(rc));
            }
            if (ot != tokens || od != dim ||
                out.size() != size_t(tokens) * size_t(dim)) {
                return kvae::make_rejected("shard-decode-shape-mismatch");
            }
            return kvae::make_ok();
        };
        add_or_die(reg, make_entry(
                "shard_r8_2b", "shard_kv",
                "SHARD low-rank base max_rank=8 + residual target_bits=2.0 "
                "group_size=32 rotate=true max_rel_error=1.0",
                enc, dec));
    }

    // 9: lattice E8 4-bit.
    {
        EncodeFn enc = [](const float * data, uint32_t tokens, uint32_t dim,
                          std::vector<uint8_t> & wire) {
            kvlattice::KvLatticeConfig c;
            c.block_size = 64;
            c.lattice = kvlattice::KvLatticeKind::E8;
            c.min_coord_bits = 4;
            c.max_coord_bits = 4;
            c.rotate = true;
            c.max_rel_error = 0.5;
            c.lossless_fallback = true;
            c.layer_id = 279;
            kvlattice::KvLatticeStats st;
            const kvlattice::KvLatticeStatus rc = kvlattice::kv_lattice_encode(
                    data, size_t(tokens) * size_t(dim), c, wire, &st);
            if (rc != kvlattice::KvLatticeStatus::Ok) {
                return status_from_reason(
                        kvlattice::kv_lattice_status_reason(rc));
            }
            return kvae::make_ok();
        };
        DecodeFn dec = [](const uint8_t * wire, size_t len, uint32_t tokens,
                          uint32_t dim, std::vector<float> & out) {
            kvlattice::KvLatticeStats st;
            const kvlattice::KvLatticeStatus rc =
                    kvlattice::kv_lattice_decode(wire, len, out, &st);
            if (rc != kvlattice::KvLatticeStatus::Ok) {
                return status_from_reason(
                        kvlattice::kv_lattice_status_reason(rc));
            }
            if (out.size() != size_t(tokens) * size_t(dim)) {
                return kvae::make_rejected("kvlattice-decode-size-mismatch");
            }
            return kvae::make_ok();
        };
        add_or_die(reg, make_entry(
                "kvlattice_e8_4b", "kv_lattice_codec",
                "KVLQ E8 lattice 4-bit block_size=64 rotate=true "
                "max_rel_error=0.5 lossless_fallback=true",
                enc, dec));
    }

    // 10: product quantization (adaptive per block, trained on the block).
    {
        EncodeFn enc = [](const float * data, uint32_t tokens, uint32_t dim,
                          std::vector<uint8_t> & wire) {
            const uint32_t vectors = tokens;
            if (vectors < 8 || dim < 1) {
                return kvae::make_nodata("pq-needs-at-least-8-vectors");
            }
            kvpq::KvPqConfig c;
            c.dim = dim;
            c.coarse_centroids = std::min<uint32_t>(8u, vectors);
            c.subquantizers = std::min<uint32_t>(4u, dim);
            c.subq_bits = 4;
            if ((1u << c.subq_bits) > vectors) {
                c.subq_bits = 2;
            }
            c.residual_stages = 1;
            c.max_iters = 6;
            c.seed = 0x9E3779B97F4A7C15ULL;
            c.force_lossless = false;
            c.exact_fallback = true;
            c.exact_fallback_max_rel_error = 0.0;
            if (!kvpq::kv_pq_config_valid(c)) {
                return kvae::make_nodata("pq-invalid-config");
            }
            kvpq::KvPqStats st;
            const kvpq::KvPqStatus rc = kvpq::kv_pq_encode(
                    data, size_t(tokens) * size_t(dim), c, wire, &st);
            if (rc != kvpq::KvPqStatus::Ok) {
                return status_from_reason(kvpq::kv_pq_status_reason(rc));
            }
            return kvae::make_ok();
        };
        DecodeFn dec = [](const uint8_t * wire, size_t len, uint32_t tokens,
                          uint32_t dim, std::vector<float> & out) {
            kvpq::KvPqStats st;
            const kvpq::KvPqStatus rc =
                    kvpq::kv_pq_decode(wire, len, out, &st);
            if (rc != kvpq::KvPqStatus::Ok) {
                return status_from_reason(kvpq::kv_pq_status_reason(rc));
            }
            if (out.size() != size_t(tokens) * size_t(dim)) {
                return kvae::make_rejected("pq-decode-size-mismatch");
            }
            return kvae::make_ok();
        };
        add_or_die(reg, make_entry(
                "pq_4b_r1", "kv_pq_codec",
                "KVPQ coarse=min(8,vectors) subq=min(4,dim) bits=4/2 "
                "residual_stages=1 max_iters=6 exact_fallback=true trained per block",
                enc, dec));
    }

    // 11: dictionary sparse coding (trained on the block, embedded in wire).
    {
        EncodeFn enc = [](const float * data, uint32_t tokens, uint32_t dim,
                          std::vector<uint8_t> & wire) {
            kvdict::KvDictTrainConfig tc;
            tc.max_atoms = 8;
            tc.svd_atoms = 4;
            tc.kmeans_atoms = 4;
            tc.max_iterations = 4;
            tc.refine_iterations = 1;
            tc.max_sparse_atoms = 4;
            tc.max_train_blocks = 64;
            tc.seed = 7;
            tc.layer_id = 279;
            tc.min_atom_energy = 1e-10;
            tc.normalize_atoms = true;
            tc.deduplicate_atoms = true;
            if (!kvdict::kv_dict_train_config_valid(tc)) {
                return kvae::make_nodata("kvdict-invalid-train-config");
            }
            kvdict::KvDictDictionary dict;
            kvdict::KvDictTrainStats ts;
            const kvdict::KvDictStatus trc =
                    kvdict::kv_dict_train_dictionary(
                            data, tokens, dim, tc, dict, &ts);
            if (trc != kvdict::KvDictStatus::Ok) {
                return status_from_reason(kvdict::kv_dict_status_reason(trc));
            }
            kvdict::KvDictCodecConfig cc;
            cc.max_sparse_atoms = 4;
            cc.coefficient_bits = 8;
            cc.min_residual_bits = 2;
            cc.max_residual_bits = 4;
            cc.max_rel_error = 0.05;
            cc.lossless_fallback = true;
            cc.max_bits_per_element = 0;
            if (!kvdict::kv_dict_config_valid(cc)) {
                return kvae::make_nodata("kvdict-invalid-codec-config");
            }
            kvdict::KvDictStats st;
            const kvdict::KvDictStatus rc = kvdict::kv_dict_encode(
                    dict, data, tokens, cc, wire, &st);
            if (rc != kvdict::KvDictStatus::Ok) {
                return status_from_reason(kvdict::kv_dict_status_reason(rc));
            }
            return kvae::make_ok();
        };
        DecodeFn dec = [](const uint8_t * wire, size_t len, uint32_t tokens,
                          uint32_t dim, std::vector<float> & out) {
            kvdict::KvDictStats st;
            const kvdict::KvDictStatus rc =
                    kvdict::kv_dict_decode(wire, len, out, &st);
            if (rc != kvdict::KvDictStatus::Ok) {
                return status_from_reason(kvdict::kv_dict_status_reason(rc));
            }
            if (out.size() != size_t(tokens) * size_t(dim)) {
                return kvae::make_rejected("kvdict-decode-size-mismatch");
            }
            return kvae::make_ok();
        };
        add_or_die(reg, make_entry(
                "dict_atoms8", "kv_dictionary_codec",
                "KVDC dictionary max_atoms=8 svd=4 kmeans=4 sparse_atoms=4 "
                "residual_bits=2..4 max_rel_error=0.05 lossless_fallback=true embedded dict",
                enc, dec));
    }

    // 12: tensor-train matrix compression.
    {
        EncodeFn enc = [](const float * data, uint32_t tokens, uint32_t dim,
                          std::vector<uint8_t> & wire) {
            kvtensor::KvTensorShape sh;
            sh.d0 = tokens;
            sh.d1 = dim;
            sh.d2 = 1;
            sh.matrix = true;
            kvtensor::KvTensorCodecConfig c;
            c.reshape = kvtensor::KvTensorReshape::AsGiven;
            c.max_rank = std::min<uint32_t>(
                    8u, std::max<uint32_t>(1u, std::min(tokens, dim)));
            c.min_rank = 1;
            c.max_rel_error = 0.05;
            c.max_abs_error = -1.0;
            c.max_bytes = 0;
            c.core_bit_ladder = {0u};
            c.lossless_fallback = true;
            c.jacobi_sweeps = 24;
            c.jacobi_tol = 1e-10;
            if (!kvtensor::kv_tensor_config_valid(c)) {
                return kvae::make_nodata("kvtt-invalid-config");
            }
            kvtensor::KvTensorEncodeStats st;
            const kvtensor::KvTensorStatus rc = kvtensor::kv_tensor_encode(
                    data, sh, c, wire, &st);
            if (rc != kvtensor::KvTensorStatus::Ok) {
                return status_from_reason(
                        kvtensor::kv_tensor_status_reason(rc));
            }
            return kvae::make_ok();
        };
        DecodeFn dec = [](const uint8_t * wire, size_t len, uint32_t tokens,
                          uint32_t dim, std::vector<float> & out) {
            kvtensor::KvTensorDecodeStats st;
            const kvtensor::KvTensorStatus rc =
                    kvtensor::kv_tensor_decode(wire, len, out, &st);
            if (rc != kvtensor::KvTensorStatus::Ok) {
                return status_from_reason(
                        kvtensor::kv_tensor_status_reason(rc));
            }
            if (out.size() != size_t(tokens) * size_t(dim)) {
                return kvae::make_rejected("kvtt-decode-size-mismatch");
            }
            return kvae::make_ok();
        };
        add_or_die(reg, make_entry(
                "tt_rank8", "kv_tensor_train_codec",
                "KVTT matrix TT max_rank=min(8,min(tokens,dim)) core_bits={0} "
                "max_rel_error=0.05 lossless_fallback=true jacobi_sweeps=24",
                enc, dec));
    }

    // 13: tiny linear autoencoder trained on the block, model embedded in wire.
    {
        EncodeFn enc = [](const float * data, uint32_t tokens, uint32_t dim,
                          std::vector<uint8_t> & wire) {
            kvae_ns::KvAeTrainConfig tc;
            tc.architecture = kvae_ns::KvAeArchitecture::Linear;
            tc.dim = dim;
            tc.latent_dim = dim <= 8 ? 2u : 8u;
            tc.hidden_dim = 0;
            tc.epochs = 20;
            tc.learning_rate = 0.02;
            tc.optimizer = kvae_ns::KvAeOptimizer::Adam;
            tc.seed = 0x9E3779B97F4A7C15ULL;
            tc.max_train_blocks = 64;
            tc.l2 = 0.0;
            if (!kvae_ns::kv_ae_train_config_valid(tc)) {
                return kvae::make_nodata("kvae-invalid-train-config");
            }
            kvae_ns::KvAeModel model;
            kvae_ns::KvAeTrainStats ts;
            const kvae_ns::KvAeStatus trc = kvae_ns::kv_ae_train(
                    data, size_t(tokens) * size_t(dim), tc, model, &ts);
            if (trc != kvae_ns::KvAeStatus::Ok) {
                return status_from_reason(kvae_ns::kv_ae_status_reason(trc));
            }
            kvae_ns::KvAeCodecConfig cc;
            cc.max_rel_error = 0.05;
            cc.max_bytes_per_block = 0;
            cc.min_width = 1;
            cc.max_width = 0;
            cc.allow_int4 = true;
            cc.allow_int8 = true;
            cc.lossless_fallback = true;
            if (!kvae_ns::kv_ae_codec_config_valid(cc)) {
                return kvae::make_nodata("kvae-invalid-codec-config");
            }
            kvae_ns::KvAeStats st;
            const kvae_ns::KvAeStatus rc = kvae_ns::kv_ae_encode(
                    model, data, size_t(tokens) * size_t(dim), cc, wire, &st);
            if (rc != kvae_ns::KvAeStatus::Ok) {
                return status_from_reason(kvae_ns::kv_ae_status_reason(rc));
            }
            return kvae::make_ok();
        };
        DecodeFn dec = [](const uint8_t * wire, size_t len, uint32_t tokens,
                          uint32_t dim, std::vector<float> & out) {
            kvae_ns::KvAeDecodeStats st;
            const kvae_ns::KvAeStatus rc =
                    kvae_ns::kv_ae_decode(wire, len, out, &st);
            if (rc != kvae_ns::KvAeStatus::Ok) {
                return status_from_reason(kvae_ns::kv_ae_status_reason(rc));
            }
            if (out.size() != size_t(tokens) * size_t(dim)) {
                return kvae::make_rejected("kvae-decode-size-mismatch");
            }
            return kvae::make_ok();
        };
        add_or_die(reg, make_entry(
                "ae_linear_latent", "kv_autoencoder",
                "KVAE linear autoencoder latent=2(dim<=8)/8 epochs=20 Adam lr=0.02 "
                "max_rel_error=0.05 lossless_fallback=true trained per block embedded model",
                enc, dec));
    }

    // 14: outlier-channel splitting codec.
    {
        EncodeFn enc = [](const float * data, uint32_t tokens, uint32_t dim,
                          std::vector<uint8_t> & wire) {
            kvoutlier::KvOutlierConfig c;
            c.block_size = 32;
            c.outlier_k = std::min<uint32_t>(4u, dim);
            c.select_mode = kvoutlier::KvOutlierSelectMode::Channel;
            c.outlier_precision = kvoutlier::KvOutlierPrecision::F16;
            c.base_bits = 4;
            c.min_bits = 2;
            c.max_bits = 8;
            c.rotate = true;
            c.adaptive_bits = true;
            c.target_rel_error = 0.05;
            c.exact_fallback = true;
            if (!kvoutlier::kv_outlier_config_valid(c, dim)) {
                return kvae::make_nodata("kvoutlier-invalid-config");
            }
            kvoutlier::KvOutlierStats st;
            const kvoutlier::KvOutlierStatus rc =
                    kvoutlier::kv_outlier_encode_block(
                            data, tokens, dim, c, wire, &st);
            if (rc != kvoutlier::KvOutlierStatus::Ok) {
                return status_from_reason(
                        kvoutlier::kv_outlier_status_reason(rc));
            }
            return kvae::make_ok();
        };
        DecodeFn dec = [](const uint8_t * wire, size_t len, uint32_t tokens,
                          uint32_t dim, std::vector<float> & out) {
            size_t rows = 0;
            size_t width = 0;
            kvoutlier::KvOutlierStats st;
            const kvoutlier::KvOutlierStatus rc =
                    kvoutlier::kv_outlier_decode_block(
                            wire, len, out, rows, width, &st);
            if (rc != kvoutlier::KvOutlierStatus::Ok) {
                return status_from_reason(
                        kvoutlier::kv_outlier_status_reason(rc));
            }
            if (rows != tokens || width != dim ||
                out.size() != size_t(tokens) * size_t(dim)) {
                return kvae::make_rejected("kvoutlier-decode-shape-mismatch");
            }
            return kvae::make_ok();
        };
        add_or_die(reg, make_entry(
                "outlier_k4", "kv_outlier_codec",
                "KVOC outlier channels k=min(4,dim) f16 dense block=32 "
                "bits=2..8 adaptive target_rel=0.05 rotate=true exact_fallback=true",
                enc, dec));
    }

    // 15: composed compression stack (bounded candidate search).
    {
        EncodeFn enc = [](const float * data, uint32_t tokens, uint32_t dim,
                          std::vector<uint8_t> & wire) {
            kvstack::StackConfig c;
            c.max_rel_error = 0.05;
            c.max_wire_bytes = 0;
            c.min_compression_ratio = 0.0;
            c.lossless_fallback = true;
            c.force_lossless = false;
            c.enable_astr = true;
            c.enable_kvql = true;
            c.enable_kvec = true;
            c.enable_outlier = true;
            c.enable_head_share = true;
            c.enable_kven_quant = true;
            c.enable_split = true;
            c.enable_wire_entropy = true;
            c.bits_ladder = {2u, 4u, 8u};
            c.rank_ladder = {1u, 2u, 4u};
            c.block_sizes = {32u, 64u};
            c.entropy_block_sizes = {256u, 4096u};
            c.outlier_k_ladder = {2u, 4u};
            c.max_rank = 4;
            c.max_candidates = 64;
            c.seed = 0x9E3779B97F4A7C15ULL;
            std::string why;
            if (!kvstack::stack_config_valid(c, &why)) {
                return status_from_reason(why);
            }
            kvstack::StackStats st;
            const kvstack::StackStatus rc = kvstack::kv_stack_compress(
                    data, tokens, dim, c, wire, &st);
            if (rc != kvstack::StackStatus::Ok) {
                return status_from_reason(kvstack::stack_status_reason(rc));
            }
            return kvae::make_ok();
        };
        DecodeFn dec = [](const uint8_t * wire, size_t len, uint32_t tokens,
                          uint32_t dim, std::vector<float> & out) {
            uint32_t ot = 0;
            uint32_t od = 0;
            kvstack::StackStats st;
            const kvstack::StackStatus rc = kvstack::kv_stack_decompress(
                    wire, len, out, &ot, &od, &st);
            if (rc != kvstack::StackStatus::Ok) {
                return status_from_reason(kvstack::stack_status_reason(rc));
            }
            if (ot != tokens || od != dim ||
                out.size() != size_t(tokens) * size_t(dim)) {
                return kvae::make_rejected("kvstack-decode-shape-mismatch");
            }
            return kvae::make_ok();
        };
        add_or_die(reg, make_entry(
                "kvstack_e05", "kv_compression_stack",
                "KVST composed stack max_rel_error=0.05 max_rank=4 "
                "candidate ladders bits{2,4,8} ranks{1,2,4} blocks{32,64} "
                "max_candidates=64 lossless_fallback=true",
                enc, dec));
    }

    // =====================================================================
    // R286 round-2 adapters (additive; the R279 entries above are unchanged).
    // =====================================================================

    // 16/17: mixed-precision tile allocator (KVMP).
    auto add_kvmp = [&](const std::string & id, bool cap_4bit,
                        double max_rel_error) {
        std::ostringstream desc;
        desc << "kv_mixed_precision_codec KVMP tile_size=64 flat row rotate=true "
                "entropy=true raw_tiles=true raw_fallback=true ladder="
             << (cap_4bit ? "{2,3,4,raw32}" : "{2,3,4,5,6,8,raw32}")
             << " max_rel_error=" << max_rel_error;
        EncodeFn enc = [cap_4bit, max_rel_error](const float * data,
                                                 uint32_t tokens, uint32_t dim,
                                                 std::vector<uint8_t> & wire) {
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
            kvmp::KvMpStats st;
            const kvmp::KvMpStatus rc = kvmp::kv_mp_encode(
                    data, size_t(tokens) * size_t(dim), c, wire, &st);
            if (rc != kvmp::KvMpStatus::Ok) {
                return status_from_reason(kvmp::kv_mp_status_reason(rc));
            }
            return kvae::make_ok();
        };
        DecodeFn dec = [](const uint8_t * wire, size_t len, uint32_t tokens,
                          uint32_t dim, std::vector<float> & out) {
            kvmp::KvMpStats st;
            const kvmp::KvMpStatus rc =
                    kvmp::kv_mp_decode(wire, len, out, &st);
            if (rc != kvmp::KvMpStatus::Ok) {
                return status_from_reason(kvmp::kv_mp_status_reason(rc));
            }
            if (out.size() != size_t(tokens) * size_t(dim)) {
                return kvae::make_rejected("kvmp-decode-size-mismatch");
            }
            return kvae::make_ok();
        };
        add_or_die(reg, make_entry(id, "kv_mixed_precision_codec", desc.str(),
                                   enc, dec));
    };
    add_kvmp("kvmp_8b_e005", false, 0.005);
    add_kvmp("kvmp_4b_e05", true, 0.05);

    // 18/19/20: block FP8 / microscaling.
    auto add_fp8 = [&](const std::string & id, kvfp8::KvFp8Format format,
                       bool adaptive_block, double max_rel_error) {
        std::ostringstream desc;
        desc << "kv_fp8_codec KVF8 format=" << kvfp8::kv_fp8_format_name(format)
             << " block_size=" << (adaptive_block ? "ladder{16,32,64,128}"
                                                 : "32")
             << " flat row rotate=true adaptive_scale=true rounding=nearest-even "
                "overflow=clamp max_rel_error="
             << max_rel_error;
        EncodeFn enc = [format, adaptive_block, max_rel_error](
                               const float * data, uint32_t tokens,
                               uint32_t dim, std::vector<uint8_t> & wire) {
            kvfp8::KvFp8Config c;
            c.format = format;
            c.rounding = kvfp8::KvFp8Rounding::NearestEven;
            c.overflow = kvfp8::KvFp8Overflow::ClampMaxFinite;
            c.block_size = 32;
            c.row_width = 0;
            c.rotate = true;
            c.adaptive_scale = true;
            c.adaptive_block_size = adaptive_block;
            c.block_size_ladder = {16u, 32u, 64u, 128u};
            c.max_rel_error = max_rel_error;
            std::string why;
            if (!kvfp8::kv_fp8_config_valid(c, &why)) {
                return status_from_reason(why);
            }
            kvfp8::KvFp8Stats st;
            const kvfp8::KvFp8Status rc = kvfp8::kv_fp8_encode(
                    data, size_t(tokens) * size_t(dim), c, wire, &st);
            if (rc != kvfp8::KvFp8Status::Ok) {
                return status_from_reason(kvfp8::kv_fp8_status_reason(rc));
            }
            return kvae::make_ok();
        };
        DecodeFn dec = [](const uint8_t * wire, size_t len, uint32_t tokens,
                          uint32_t dim, std::vector<float> & out) {
            kvfp8::KvFp8Stats st;
            const kvfp8::KvFp8Status rc =
                    kvfp8::kv_fp8_decode(wire, len, out, &st);
            if (rc != kvfp8::KvFp8Status::Ok) {
                return status_from_reason(kvfp8::kv_fp8_status_reason(rc));
            }
            if (out.size() != size_t(tokens) * size_t(dim)) {
                return kvae::make_rejected("kvfp8-decode-size-mismatch");
            }
            return kvae::make_ok();
        };
        add_or_die(reg, make_entry(id, "kv_fp8_codec", desc.str(), enc, dec));
    };
    add_fp8("fp8_e4m3_32", kvfp8::KvFp8Format::E4M3, false, 0.0);
    add_fp8("fp8_e5m2_32", kvfp8::KvFp8Format::E5M2, false, 0.0);
    add_fp8("fp8_e4m3_adapt", kvfp8::KvFp8Format::E4M3, true, 0.03);

    // 21: spectral phase-space / water-filled lattice residual (SPTK).
    // Its preconditioner is defined only on power-of-two rows and cols, so on
    // the 22-token captured slots and 24-token synthetic fixtures it honestly
    // falls back to the exact raw wire (recorded, never hidden).
    {
        EncodeFn enc = [](const float * data, uint32_t tokens, uint32_t dim,
                          std::vector<uint8_t> & wire) {
            sptk::SptkConfig c;
            c.transform = sptk::SptkTransform::Hadamard2D;
            c.lattice = sptk::SptkLattice::E8;
            c.base_rank = 2;
            c.group_size = 32;
            c.avg_bits = 4;
            c.min_coord_bits = 2;
            c.max_coord_bits = 8;
            c.max_rel_error = 0.05;
            c.error_feedback = true;
            c.ef_gain = 1.0f;
            c.entropy_rle = true;
            c.lossless_fallback = true;
            c.search = true;
            c.enable_tail = true;
            c.enable_base = true;
            c.layer_id = 286;
            std::string why;
            if (!sptk::sptk_config_valid(c, &why)) {
                return status_from_reason(why);
            }
            sptk::SptkStats st;
            const sptk::SptkStatus rc =
                    sptk::sptk_encode(data, tokens, dim, c, wire, &st);
            if (rc != sptk::SptkStatus::Ok) {
                return status_from_reason(sptk::sptk_status_reason(rc));
            }
            return kvae::make_ok();
        };
        DecodeFn dec = [](const uint8_t * wire, size_t len, uint32_t tokens,
                          uint32_t dim, std::vector<float> & out) {
            sptk::SptkStats st;
            const sptk::SptkStatus rc =
                    sptk::sptk_decode(wire, len, out, &st);
            if (rc != sptk::SptkStatus::Ok) {
                return status_from_reason(sptk::sptk_status_reason(rc));
            }
            if (out.size() != size_t(tokens) * size_t(dim)) {
                return kvae::make_rejected("sptk-decode-size-mismatch");
            }
            return kvae::make_ok();
        };
        add_or_die(reg, make_entry(
                "sptk_e8_4b", "sptk_codec",
                "SPTK VW-LRC E8 avg_bits=4 group=32 base_rank=2 H2D search=true "
                "error_feedback=true entropy_rle=true max_rel_error=0.05 "
                "lossless_fallback=true (power-of-two shapes only)",
                enc, dec));
    }

    // 22/23: nonuniform scalar Lloyd-Max codebooks (shared per block).
    auto add_lloyd = [&](const std::string & id, uint16_t levels) {
        std::ostringstream desc;
        desc << "kv_lloyd_max_codec KVLM levels=" << levels
             << " scope=shared rotate=true init=gaussian max_iters=16 "
                "exact_fallback=true max_rel_error=0 (unconstrained)";
        EncodeFn enc = [levels](const float * data, uint32_t tokens,
                                uint32_t dim, std::vector<uint8_t> & wire) {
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
                return status_from_reason(why);
            }
            kvlloyd::LloydStats st;
            const kvlloyd::LloydStatus rc = kvlloyd::lloyd_encode(
                    data, size_t(tokens) * size_t(dim), c, wire, &st);
            if (rc != kvlloyd::LloydStatus::Ok) {
                return status_from_reason(kvlloyd::lloyd_status_reason(rc));
            }
            return kvae::make_ok();
        };
        DecodeFn dec = [](const uint8_t * wire, size_t len, uint32_t tokens,
                          uint32_t dim, std::vector<float> & out) {
            kvlloyd::LloydStats st;
            const kvlloyd::LloydStatus rc =
                    kvlloyd::lloyd_decode(wire, len, out, &st);
            if (rc != kvlloyd::LloydStatus::Ok) {
                return status_from_reason(kvlloyd::lloyd_status_reason(rc));
            }
            if (out.size() != size_t(tokens) * size_t(dim)) {
                return kvae::make_rejected("kvlloyd-decode-size-mismatch");
            }
            return kvae::make_ok();
        };
        add_or_die(reg, make_entry(id, "kv_lloyd_max_codec", desc.str(), enc,
                                   dec));
    };
    add_lloyd("lloyd_4b_shared", 16);
    add_lloyd("lloyd_8b_shared", 256);

    // =====================================================================
    // R348 round-3 adapters (additive; every R279/R286 entry is unchanged).
    // =====================================================================

    // 24: calibrated hybrid (KVCH). The public API only encodes through a
    // trained model, so each K/V attention block is calibrated on itself with
    // a bounded deterministic grid (in-sample; no held-out calibration claim).
    {
        const std::string id = "kvch_hybrid";
        EncodeFn enc = [id](const float * data, uint32_t tokens, uint32_t dim,
                            std::vector<uint8_t> & wire) {
            kvch::HybridConfig c;
            c.transform_dim = std::min<uint32_t>(64u, dim);
            c.quant_block = 32;
            c.calib_bits = 4;
            c.use_calibrator_search = true;
            c.include_identity = true;
            c.include_hadamard = true;
            c.include_block_hadamard = true;
            c.include_random = true;
            c.include_channel_scale = true;
            c.random_seeds = 1;
            // Bounded inner grid (same bounds as the R342 round-4 KVCH row).
            c.kvmp_tile_sizes = {64};
            c.kvmp_error_bounds = {0.02};
            c.kvre_block_sizes = {32};
            c.kvre_bits = {8};
            c.kvre_adaptive = false;
            c.allow_outlier_split = true;
            c.outlier_sigmas = {4.0};
            c.max_rel_error = 0.02;
            std::string why;
            if (!kvch::hybrid_config_valid(c, &why)) {
                return status_from_reason("NODATA:invalid-config:" + why);
            }
            kvch::HybridModel model;
            const kvch::KvChStatus trc =
                    kvch::kv_ch_train(data, tokens, dim, c, model);
            if (!kvch::kv_ch_ok(trc)) {
                return status_from_reason(kvch::kv_ch_status_reason(trc));
            }
            kvch::HybridStats st;
            const kvch::KvChStatus rc =
                    kvch::kv_ch_encode(data, tokens, dim, model, wire, &st);
            if (!kvch::kv_ch_ok(rc)) {
                return status_from_reason(kvch::kv_ch_status_reason(rc));
            }
            CodecNotes & n = codec_notes()[id];
            ++n.calls;
            n.wire_bytes += st.wire_bytes;
            n.raw_bytes += st.raw_bytes;
            if (st.raw_fallback) ++n.raw_fallbacks;
            if (st.calibrated) ++n.calibrated_transforms;
            n.outliers += st.outliers;
            if (st.inner_kvre) {
                ++n.kvre_inner;
            } else {
                ++n.kvmp_inner;
            }
            ++n.transform_kinds[kvrot::transform_kind_name(st.transform_kind)];
            return kvae::make_ok();
        };
        DecodeFn dec = [](const uint8_t * wire, size_t len, uint32_t tokens,
                          uint32_t dim, std::vector<float> & out) {
            uint32_t orows = 0;
            uint32_t owidth = 0;
            kvch::HybridStats st;
            const kvch::KvChStatus rc = kvch::kv_ch_decode(
                    wire, len, out, &orows, &owidth, &st);
            if (!kvch::kv_ch_ok(rc)) {
                return status_from_reason(kvch::kv_ch_status_reason(rc));
            }
            if (orows != tokens || owidth != dim ||
                out.size() != size_t(tokens) * size_t(dim)) {
                return kvae::make_rejected("kvch-decode-shape-mismatch");
            }
            return kvae::make_ok();
        };
        add_or_die(reg, make_entry(
                id, "kv_calibrated_hybrid",
                "KVCH calibrated hybrid transform_dim=min(64,W) quant_block=32 "
                "calib_bits=4 transforms{identity,hadamard,block-hadamard,"
                "random1,channel-scale,calibrator-best} inner kvmp{tile=64,"
                "e=0.02} kvre{block=32,bits=8} outlier_sigma=4 max_rel_error=0.02 "
                "trained per K/V block on that block (in-sample)",
                enc, dec));
    }

    // 25/26: residual vector quantization (RVQ). Codebooks are trained inside
    // encode on the block and carried in the wire; exact_fallback=true so a
    // lossless raw lane is used instead of a silent lossy result.
    auto add_rvq = [&](const std::string & id, uint32_t stages) {
        EncodeFn enc = [id, stages](const float * data, uint32_t tokens,
                                    uint32_t dim,
                                    std::vector<uint8_t> & wire) {
            kvrvq::KvRvqConfig c;
            c.row_width = dim;
            c.sub_dim = 8;
            c.subquantizers = 8;
            c.stages = stages;
            c.bits = 4;
            c.max_iters = 6;
            c.rotate = true;
            c.row_rotate = false;
            c.adaptive_stages = false;
            c.exact_fallback = true;
            c.max_rel_error = 0.0;
            std::string why;
            if (!kvrvq::kv_rvq_config_valid(c, &why)) {
                return status_from_reason("NODATA:invalid-config:" + why);
            }
            kvrvq::KvRvqStats st;
            const kvrvq::KvRvqStatus rc = kvrvq::kv_rvq_encode(
                    data, size_t(tokens) * size_t(dim), c, wire, &st);
            if (!kvrvq::kv_rvq_ok(rc)) {
                return status_from_reason(kvrvq::kv_rvq_status_reason(rc));
            }
            CodecNotes & n = codec_notes()[id];
            ++n.calls;
            n.wire_bytes += st.wire_bytes;
            n.raw_bytes += st.raw_bytes;
            if (st.lossless) ++n.lossless_wires;
            if (st.exact_fallback) ++n.raw_fallbacks;
            n.codebook_bytes += st.codebook_bytes;
            n.code_bytes += st.code_bytes;
            n.scale_bytes += st.scale_bytes;
            n.row_tag_bytes += st.row_tag_bytes;
            n.raw_row_bytes += st.raw_row_bytes;
            n.adaptive_truncated_rows += st.rows_adaptive_truncated;
            return kvae::make_ok();
        };
        DecodeFn dec = [](const uint8_t * wire, size_t len, uint32_t tokens,
                          uint32_t dim, std::vector<float> & out) {
            kvrvq::KvRvqStats st;
            const kvrvq::KvRvqStatus rc =
                    kvrvq::kv_rvq_decode(wire, len, out, &st);
            if (!kvrvq::kv_rvq_ok(rc)) {
                return status_from_reason(kvrvq::kv_rvq_status_reason(rc));
            }
            if (out.size() != size_t(tokens) * size_t(dim)) {
                return kvae::make_rejected("kvrvq-decode-size-mismatch");
            }
            return kvae::make_ok();
        };
        std::ostringstream desc;
        desc << "kv_rvq_codec RVQ sub_dim=8 subquantizers=8 stages=" << stages
             << " bits=4 rotate=true max_iters=6 exact_fallback=true "
                "max_rel_error=0 (codebooks trained on the block, carried in "
                "the wire)";
        add_or_die(reg, make_entry(id, "kv_rvq_codec", desc.str(), enc, dec));
    };
    add_rvq("rvq_1s_4b", 1);
    add_rvq("rvq_2s_4b", 2);
}

std::string read_file(const std::string & path, bool * ok = nullptr) {
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        if (ok != nullptr) {
            *ok = false;
        }
        return std::string();
    }
    std::ostringstream ss;
    ss << f.rdbuf();
    if (ok != nullptr) {
        *ok = true;
    }
    return ss.str();
}

std::string parent_dir(const std::string & path) {
    const size_t pos = path.find_last_of('/');
    if (pos == std::string::npos) {
        return ".";
    }
    if (pos == 0) {
        return "/";
    }
    return path.substr(0, pos);
}

std::string json_quoted_value(const std::string & text, size_t from,
                              const std::string & key) {
    const std::string needle = "\"" + key + "\"";
    size_t p = text.find(needle, from);
    if (p == std::string::npos) {
        return std::string();
    }
    p = text.find(':', p + needle.size());
    if (p == std::string::npos) {
        return std::string();
    }
    ++p;
    while (p < text.size() &&
           (text[p] == ' ' || text[p] == '\n' || text[p] == '\r' ||
            text[p] == '\t')) {
        ++p;
    }
    if (p >= text.size() || text[p] != '"') {
        return std::string();
    }
    ++p;
    std::string out;
    while (p < text.size()) {
        const char c = text[p++];
        if (c == '\\' && p < text.size()) {
            const char e = text[p++];
            if (e == 'n') {
                out.push_back('\n');
            } else if (e == 't') {
                out.push_back('\t');
            } else if (e == '"' || e == '\\' || e == '/') {
                out.push_back(e);
            } else {
                out.push_back(e);
            }
        } else if (c == '"') {
            break;
        } else {
            out.push_back(c);
        }
    }
    return out;
}

std::string extract_meta_string(const std::string & meta,
                                const std::string & anchor,
                                const std::string & key) {
    size_t start = 0;
    if (!anchor.empty()) {
        const std::string need = "\"" + anchor + "\"";
        const size_t p = meta.find(need);
        if (p == std::string::npos) {
            return std::string();
        }
        start = p + need.size();
    }
    return json_quoted_value(meta, start, key);
}

struct FixtureOut {
    std::string fixture_id;
    std::string label;
    std::string status;
    std::string data_provenance;
    std::string query_provenance;
    std::string r240_fixture_label;
    uint32_t layers = 0;
    uint32_t heads = 0;
    uint32_t tokens = 0;
    uint32_t dim = 0;
    uint32_t queries = 0;
    uint64_t query_seed = 0;
    std::vector<uint32_t> query_positions;
    std::string keys_sha256;
    std::string values_sha256;
    std::string queries_sha256;
    uint32_t top_k = 0;
    uint32_t proxy_logits = 0;
    bool report_present = false;
    kvae::AttentionEvalReport report;
};

FixtureOut run_fixture(const std::string & fixture_id,
                       const std::string & label,
                       kvae::AttentionInput input,
                       const kvae::AttentionCodecRegistry & reg,
                       const kvae::AttentionEvalConfig & cfg) {
    FixtureOut fx;
    fx.fixture_id = fixture_id;
    fx.label = label;
    fx.layers = input.shape.layers;
    fx.heads = input.shape.heads;
    fx.tokens = input.shape.tokens;
    fx.dim = input.shape.dim;
    fx.queries = input.queries;
    fx.query_seed = input.query_seed;
    fx.query_positions = input.query_positions;
    fx.top_k = cfg.top_k;
    fx.proxy_logits = cfg.proxy_logits;
    fx.data_provenance = input.data_provenance;
    fx.query_provenance = input.query_provenance;
    const kvae::Status resolved = kvae::resolve_attention_queries(input);
    if (!resolved.ok()) {
        fx.status = resolved.token();
        return fx;
    }
    fx.queries = input.queries;
    fx.query_positions = input.query_positions;
    fx.keys_sha256 = kvae::tensor_sha256(input.keys);
    fx.values_sha256 = kvae::tensor_sha256(input.values);
    fx.queries_sha256 = kvae::tensor_sha256(input.query);
    kvae::AttentionEvalRequest req;
    req.input = std::move(input);
    req.config = cfg;
    kvae::AttentionEvalReport rep =
            kvae::evaluate_attention_compression(req, reg);
    fx.status = rep.status.token();
    fx.r240_fixture_label = rep.fixture_label;
    fx.data_provenance = rep.data_provenance;
    fx.query_provenance = rep.query_provenance;
    fx.report_present = true;
    fx.report = std::move(rep);
    return fx;
}

std::string pareto_view_json(const kvae::AttentionEvalReport & rep,
                             kvae::ParetoMetric metric) {
    std::vector<kvae::ParetoPoint> pts;
    for (const kvae::CodecEvalRow & r : rep.rows) {
        if (!r.status.ok() || !r.metrics.defined) {
            continue;
        }
        double err = r.metrics.output_relative_error;
        if (metric == kvae::ParetoMetric::SoftmaxKl) {
            err = r.metrics.softmax_kl;
        } else if (metric == kvae::ParetoMetric::SoftmaxTv) {
            err = r.metrics.softmax_tv;
        }
        pts.push_back(kvae::ParetoPoint{r.codec_id, err,
                                        r.metrics.compression_ratio});
    }
    const kvae::ParetoAnalysis pa = kvae::analyze_pareto(pts);
    std::ostringstream o;
    o << "{\"metric\":" << jstr(kvae::pareto_metric_name(metric))
      << ",\"frontier_ids\":[";
    for (size_t i = 0; i < pa.frontier_ids.size(); ++i) {
        if (i != 0) o << ",";
        o << jstr(pa.frontier_ids[i]);
    }
    o << "],\"dominance\":[";
    for (size_t i = 0; i < pa.dominance.size(); ++i) {
        if (i != 0) o << ",";
        o << "{\"dominator\":" << jstr(pa.dominance[i].dominator)
          << ",\"dominated\":" << jstr(pa.dominance[i].dominated) << "}";
    }
    o << "],\"ranking\":[";
    for (size_t i = 0; i < pa.ranking.size(); ++i) {
        const kvae::ParetoRankEntry & e = pa.ranking[i];
        if (i != 0) o << ",";
        o << "{\"id\":" << jstr(e.id)
          << ",\"error_rank\":" << e.error_rank
          << ",\"pareto_rank\":" << e.pareto_rank
          << ",\"on_frontier\":" << (e.on_frontier ? "true" : "false")
          << ",\"dominated_by\":" << e.dominated_by << "}";
    }
    o << "]}";
    return o.str();
}

std::string fixture_json(const FixtureOut & fx) {
    std::ostringstream o;
    o << "{";
    o << "\"fixture_id\":" << jstr(fx.fixture_id);
    o << ",\"label\":" << jstr(fx.label);
    o << ",\"status\":" << jstr(fx.status);
    o << ",\"data_provenance\":" << jstr(fx.data_provenance);
    o << ",\"query_provenance\":" << jstr(fx.query_provenance);
    o << ",\"r240_fixture_label\":" << jstr(fx.r240_fixture_label);
    o << ",\"shape\":{\"layers\":" << fx.layers
      << ",\"heads\":" << fx.heads
      << ",\"tokens\":" << fx.tokens
      << ",\"dim\":" << fx.dim << "}";
    o << ",\"queries\":" << fx.queries;
    o << ",\"query_seed_hex\":" << jstr([&] {
        char buf[32];
        std::snprintf(buf, sizeof(buf), "%016llx",
                      static_cast<unsigned long long>(fx.query_seed));
        return std::string(buf);
    }());
    o << ",\"query_positions\":[";
    for (size_t i = 0; i < fx.query_positions.size(); ++i) {
        if (i != 0) o << ",";
        o << fx.query_positions[i];
    }
    o << "]";
    o << ",\"keys_sha256\":" << jstr(fx.keys_sha256);
    o << ",\"values_sha256\":" << jstr(fx.values_sha256);
    o << ",\"queries_sha256\":" << jstr(fx.queries_sha256);
    o << ",\"eval_config\":{\"top_k\":" << fx.top_k
      << ",\"proxy_logits\":" << fx.proxy_logits
      << ",\"control_id\":\"identity_fp32\""
      << ",\"pareto_metric\":\"output-relative-error\"}";
    o << ",\"r240_report_present\":" << (fx.report_present ? "true" : "false");
    if (fx.report_present) {
        const bool seal_ok = kvae::verify_report_seal(fx.report);
        o << ",\"r240_report_seal_valid\":"
          << (seal_ok ? "true" : "false");
        o << ",\"r240_report_sha256\":"
          << jstr(fx.report.receipt_sha256);
        o << ",\"r240_report_canonical_json\":"
          << jstr(fx.report.receipt_json);
        o << ",\"pareto_views\":["
          << pareto_view_json(fx.report, kvae::ParetoMetric::OutputRelativeError)
          << "," << pareto_view_json(fx.report, kvae::ParetoMetric::SoftmaxKl)
          << "," << pareto_view_json(fx.report, kvae::ParetoMetric::SoftmaxTv)
          << "]";
    }
    o << "}";
    return o.str();
}

std::string codec_notes_json() {
    std::ostringstream o;
    o << "{";
    bool first = true;
    for (const auto & kv : codec_notes()) {
        if (!first) o << ",";
        first = false;
        const CodecNotes & n = kv.second;
        o << jstr(kv.first) << ":{"
          << "\"calls\":" << n.calls
          << ",\"wire_bytes_sum\":" << n.wire_bytes
          << ",\"raw_bytes_sum\":" << n.raw_bytes
          << ",\"raw_fallbacks\":" << n.raw_fallbacks
          << ",\"lossless_wires\":" << n.lossless_wires
          << ",\"calibrated_transforms\":" << n.calibrated_transforms
          << ",\"outliers\":" << n.outliers
          << ",\"kvmp_inner\":" << n.kvmp_inner
          << ",\"kvre_inner\":" << n.kvre_inner
          << ",\"codebook_bytes_sum\":" << n.codebook_bytes
          << ",\"code_bytes_sum\":" << n.code_bytes
          << ",\"scale_bytes_sum\":" << n.scale_bytes
          << ",\"row_tag_bytes_sum\":" << n.row_tag_bytes
          << ",\"raw_row_bytes_sum\":" << n.raw_row_bytes
          << ",\"adaptive_truncated_rows\":" << n.adaptive_truncated_rows
          << ",\"transform_kind_counts\":{";
        bool f2 = true;
        for (const auto & tk : n.transform_kinds) {
            if (!f2) o << ",";
            f2 = false;
            o << jstr(tk.first) << ":" << tk.second;
        }
        o << "}}";
    }
    o << "}";
    return o.str();
}

struct Options {
    std::string capture = kvae::default_capture_path();
    std::string out = "/tmp/opencode/r348/raw_summary.json";
    bool synthetic_only = false;
    uint32_t max_slots = 6;
    uint32_t queries = 4;
    uint32_t top_k = 4;
    uint32_t proxy_logits = 8;
};

void usage(const char * argv0) {
    std::printf(
            "Usage: %s [--capture PATH] [--out PATH] [--synthetic-only] "
            "[--max-slots N] [--queries N] [--top-k N] [--proxy-logits N]\n",
            argv0);
}

bool parse_u32(const char * s, uint32_t & out) {
    if (s == nullptr || *s == '\0') return false;
    char * end = nullptr;
    const unsigned long v = std::strtoul(s, &end, 10);
    if (end == s || *end != '\0') return false;
    if (v == 0 || v > 65535ul) return false;
    out = static_cast<uint32_t>(v);
    return true;
}

} // namespace

int main(int argc, char ** argv) {
    Options opt;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto need = [&](const char * flag) -> const char * {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "NODATA:invalid-arg:%s\n", flag);
                std::exit(3);
            }
            return argv[++i];
        };
        if (a == "--capture") {
            opt.capture = need("--capture");
        } else if (a == "--out") {
            opt.out = need("--out");
        } else if (a == "--synthetic-only") {
            opt.synthetic_only = true;
        } else if (a == "--max-slots") {
            if (!parse_u32(need("--max-slots"), opt.max_slots)) {
                std::fprintf(stderr, "NODATA:invalid-arg:--max-slots\n");
                return 3;
            }
        } else if (a == "--queries") {
            if (!parse_u32(need("--queries"), opt.queries)) {
                std::fprintf(stderr, "NODATA:invalid-arg:--queries\n");
                return 3;
            }
        } else if (a == "--top-k") {
            if (!parse_u32(need("--top-k"), opt.top_k)) {
                std::fprintf(stderr, "NODATA:invalid-arg:--top-k\n");
                return 3;
            }
        } else if (a == "--proxy-logits") {
            if (!parse_u32(need("--proxy-logits"), opt.proxy_logits)) {
                std::fprintf(stderr,
                             "NODATA:invalid-arg:--proxy-logits\n");
                return 3;
            }
        } else if (a == "-h" || a == "--help") {
            usage(argv[0]);
            return 0;
        } else {
            std::fprintf(stderr, "NODATA:invalid-arg:%s\n", a.c_str());
            usage(argv[0]);
            return 3;
        }
    }

    kvae::AttentionCodecRegistry reg;
    register_codecs(reg);

    kvae::AttentionEvalConfig eval_cfg;
    eval_cfg.top_k = opt.top_k;
    eval_cfg.control_id = "identity_fp32";
    eval_cfg.require_lossless_control = true;
    eval_cfg.control_max_output_error = 1e-12;
    eval_cfg.control_max_softmax_kl = 1e-12;
    eval_cfg.control_ratio_tolerance = 1e-12;
    eval_cfg.proxy_logits = opt.proxy_logits;
    eval_cfg.pareto_metric = kvae::ParetoMetric::OutputRelativeError;

    // Capture metadata (optional, read-only). Never embeds raw KV/prompts.
    std::string cap_meta_path = parent_dir(opt.capture) + "/capture_meta.json";
    bool cap_meta_ok = false;
    const std::string cap_meta = read_file(cap_meta_path, &cap_meta_ok);
    const std::string cap_meta_sha =
            cap_meta_ok ? kvae::sha256_hex(cap_meta) : std::string();
    const std::string model_file_sha =
            cap_meta_ok ? extract_meta_string(cap_meta, "",
                                              "model_file_sha256")
                        : std::string();
    const std::string model_name =
            cap_meta_ok ? extract_meta_string(cap_meta, "", "model_name")
                        : std::string();
    const std::string model_arch =
            cap_meta_ok ? extract_meta_string(cap_meta, "", "model_arch")
                        : std::string();
    const std::string model_basename =
            cap_meta_ok ? extract_meta_string(cap_meta, "", "model_basename")
                        : std::string();
    const std::string model_path =
            cap_meta_ok ? extract_meta_string(cap_meta, "", "model_path")
                        : std::string();
    const std::string state_blob_sha =
            cap_meta_ok ? extract_meta_string(cap_meta, "state_blob",
                                              "sha256")
                        : std::string();
    const std::string meta_extract_sha =
            cap_meta_ok ? extract_meta_string(cap_meta, "parse",
                                              "extract_sha256")
                        : std::string();

    // Captured KV fixtures (OBSERVED-CAPTURED).
    std::vector<FixtureOut> fixtures;
    kvae::CapturedKvResult cap;
    std::string cap_status;
    if (!opt.synthetic_only) {
        cap = kvae::load_captured_kv_file(opt.capture);
        cap_status = cap.status.token();
        if (cap.status.ok()) {
            const uint32_t nslots = uint32_t(
                    std::min<size_t>(cap.bundle.layers.size(), opt.max_slots));
            for (uint32_t si = 0; si < nslots; ++si) {
                kvae::AttentionInput in;
                kvae::CaptureQuerySpec qs;
                qs.queries = opt.queries;
                qs.seed = kCapturedQuerySeed;
                qs.spread_positions = true;
                const kvae::Status cst =
                        kvae::make_capture_attention_input(cap.bundle, si, qs,
                                                           in);
                const uint32_t attn_slot = cap.bundle.layers[si].attn_slot;
                const std::string fid =
                        "captured_slot_" + std::to_string(attn_slot);
                if (!cst.ok()) {
                    FixtureOut fx;
                    fx.fixture_id = fid;
                    fx.label = "OBSERVED-CAPTURED";
                    fx.status = cst.token();
                    fx.data_provenance = "OBSERVED:captured-kv";
                    fx.query_provenance = "SYNTHETIC:seeded-query";
                    fixtures.push_back(std::move(fx));
                    continue;
                }
                fixtures.push_back(run_fixture(
                        fid, "OBSERVED-CAPTURED", std::move(in), reg,
                        eval_cfg));
            }
        } else {
            FixtureOut fx;
            fx.fixture_id = "captured_kv";
            fx.label = "OBSERVED-CAPTURED";
            fx.status = cap.status.token();
            fx.data_provenance = "OBSERVED:captured-kv";
            fx.query_provenance = "SYNTHETIC:seeded-query";
            fixtures.push_back(std::move(fx));
        }
    } else {
        cap_status = "NODATA:synthetic-only-skipped";
    }

    // Synthetic fixtures (explicitly SYNTHETIC).
    struct SynthDef {
        const char * id;
        kvae::AttentionPattern pattern;
        uint64_t seed;
    };
    const SynthDef synth_defs[] = {
            {"synthetic_clustered", kvae::AttentionPattern::Clustered,
             kSyntheticSeed0},
            {"synthetic_lowrank", kvae::AttentionPattern::LowRank,
             kSyntheticSeed1},
            {"synthetic_outlier", kvae::AttentionPattern::Outlier,
             kSyntheticSeed2},
    };
    for (const SynthDef & sd : synth_defs) {
        kvae::SyntheticAttentionSpec spec;
        spec.pattern = sd.pattern;
        spec.layers = 1;
        spec.heads = 2;
        spec.tokens = 24;
        spec.queries = 4;
        spec.dim = 8;
        spec.seed = sd.seed;
        kvae::AttentionInput in = kvae::make_synthetic_attention_input(spec);
        fixtures.push_back(run_fixture(sd.id, "SYNTHETIC", std::move(in), reg,
                                       eval_cfg));
    }

    std::ostringstream o;
    o << "{";
    o << "\"module\":\"r348-kv-attention-bench-round3\"";
    o << ",\"execution_class\":\"classical-cpu-deterministic\"";
    o << ",\"scope\":"
      << jstr(kvae::scope_note());
    o << ",\"r240_module_version\":" << jstr(kvae::module_version());
    o << ",\"config\":{"
      << "\"top_k\":" << eval_cfg.top_k
      << ",\"proxy_logits\":" << eval_cfg.proxy_logits
      << ",\"queries_per_capture_slot\":" << opt.queries
      << ",\"captured_query_positions\":\"tokens-queries..tokens-1\""
      << ",\"captured_query_seed_hex\":"
      << jstr([&] {
          char buf[32];
          std::snprintf(buf, sizeof(buf), "%016llx",
                        static_cast<unsigned long long>(kCapturedQuerySeed));
          return std::string(buf);
      }())
      << ",\"synthetic_fixture_shape\":{\"layers\":1,\"heads\":2,"
         "\"tokens\":24,\"dim\":8,\"queries\":4}"
      << ",\"synthetic_seeds_hex\":["
      << jstr([&] {
          char buf[32];
          std::snprintf(buf, sizeof(buf), "%016llx",
                        static_cast<unsigned long long>(kSyntheticSeed0));
          return std::string(buf);
      }())
      << "," << jstr([&] {
          char buf[32];
          std::snprintf(buf, sizeof(buf), "%016llx",
                        static_cast<unsigned long long>(kSyntheticSeed1));
          return std::string(buf);
      }())
      << "," << jstr([&] {
          char buf[32];
          std::snprintf(buf, sizeof(buf), "%016llx",
                        static_cast<unsigned long long>(kSyntheticSeed2));
          return std::string(buf);
      }())
      << "]"
      << ",\"codec_wire_policy\":\"K and V encoded independently per "
         "attention block; encoded_bytes = sum of both wire sizes\""
      << "}";
    o << ",\"capture\":{"
      << "\"path\":" << jstr(opt.capture)
      << ",\"status\":" << jstr(cap_status)
      << ",\"meta_path\":" << jstr(cap_meta_path)
      << ",\"meta_present\":" << (cap_meta_ok ? "true" : "false")
      << ",\"meta_sha256\":" << jstr(cap_meta_sha)
      << ",\"model_file_sha256\":" << jstr(model_file_sha)
      << ",\"model_name\":" << jstr(model_name)
      << ",\"model_arch\":" << jstr(model_arch)
      << ",\"model_basename\":" << jstr(model_basename)
      << ",\"model_path\":" << jstr(model_path)
      << ",\"state_blob_sha256\":" << jstr(state_blob_sha)
      << ",\"meta_extract_sha256\":" << jstr(meta_extract_sha);
    if (cap.status.ok() && !opt.synthetic_only) {
        o << ",\"file_bytes\":" << cap.bundle.file_bytes
          << ",\"extract_sha256\":" << jstr(cap.bundle.sha256)
          << ",\"slots\":" << cap.bundle.slots
          << ",\"cells\":" << cap.bundle.cells
          << ",\"n_head_kv\":" << cap.bundle.n_head_kv
          << ",\"head_dim\":" << cap.bundle.head_dim
          << ",\"v_trans\":" << cap.bundle.v_trans;
    } else if (!opt.synthetic_only) {
        o << ",\"reason\":" << jstr(cap.status.token());
    }
    o << "}";
    o << ",\"registry\":[";
    const std::vector<kvae::AttentionCodecEntry> & entries = reg.entries();
    for (size_t i = 0; i < entries.size(); ++i) {
        if (i != 0) o << ",";
        o << "{\"id\":" << jstr(entries[i].id)
          << ",\"family\":" << jstr(entries[i].family)
          << ",\"description\":" << jstr(entries[i].description)
          << ",\"lossless_control\":"
          << (entries[i].lossless_control ? "true" : "false")
          << ",\"synthetic_baseline\":"
          << (entries[i].synthetic_baseline ? "true" : "false") << "}";
    }
    o << "]";
    o << ",\"adapter_notes\":" << codec_notes_json();
    o << ",\"fixtures\":[";
    for (size_t i = 0; i < fixtures.size(); ++i) {
        if (i != 0) o << ",";
        o << fixture_json(fixtures[i]);
    }
    o << "]";
    o << "}";

    std::ofstream out(opt.out, std::ios::binary | std::ios::trunc);
    if (!out) {
        std::fprintf(stderr, "NODATA:output-unwritable:%s\n",
                     opt.out.c_str());
        return 4;
    }
    out << o.str() << "\n";
    out.close();
    if (!out) {
        std::fprintf(stderr, "NODATA:output-write-failed:%s\n",
                     opt.out.c_str());
        return 4;
    }

    size_t obs = 0;
    size_t syn = 0;
    for (const FixtureOut & fx : fixtures) {
        if (fx.label == "OBSERVED-CAPTURED") ++obs;
        if (fx.label == "SYNTHETIC") ++syn;
    }
    std::printf("BENCH_CODECS=%zu\n", entries.size());
    std::printf("BENCH_FIXTURES=%zu OBSERVED_CAPTURED=%zu SYNTHETIC=%zu\n",
                fixtures.size(), obs, syn);
    std::printf("BENCH_CAPTURE_STATUS=%s\n", cap_status.c_str());
    std::printf("BENCH_RAW_OUT=%s\n", opt.out.c_str());
    return 0;
}
