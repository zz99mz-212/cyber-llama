// SPDX-License-Identifier: MIT
// Provenance-Declaration: cyber-llama fork addition (commit 128a487c7, module server_kv_runtime_bridge; rights MIT-llama-fork; base LICENSE MIT, NOTICE.cyber.md).
// Origin: standard-engineering.
// Clean-room: authored for cyber-llama from published algorithms, standard mathematics, public specifications and concept-level design notes; no third-party or sibling-repository code copied (NOTICE.cyber.md section 2).
// Provenance note: author declaration observed on disk; not an independent legal attestation.
// -----------------------------------------------------------------------------
// R364 clean-room deterministic server KV configuration -> attention-aware
// runtime bridge prototype implementation.
//
// Purely CLASSICAL CPU composition of completed prototypes. No quantum
// algorithm, quantum speedup, GPU/accelerator or physical-spacetime claim.
// Synthetic fixtures only; deterministic SHA-256 receipts.
// -----------------------------------------------------------------------------

#include "cyber_llama/server_kv_runtime_bridge.hpp"

#include "cyber_llama/kv_codec_guard.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <map>
#include <set>
#include <utility>

namespace cyber_llama {
namespace serverkvrt {

namespace {

constexpr const char * kModuleVersion = "R364-server-kv-runtime-bridge-v1";
constexpr const char * kExecutionClass = "classical-cpu-deterministic";
constexpr const char * kScopeNote =
        "classical-cpu-deterministic server KV configuration -> attention-aware "
        "runtime bridge; SYNTHETIC proof-obligation fixtures; no-quantum, "
        "no-gpu, no-wall-clock, no-real-model-quality claim";

// -----------------------------------------------------------------------------
// Small serialization helpers
// -----------------------------------------------------------------------------

std::string json_escape(const std::string & in) {
    std::string out;
    out.reserve(in.size() + 8u);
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

std::string jstr(const std::string & s) {
    return std::string("\"") + json_escape(s) + "\"";
}

std::string jbool(bool b) { return b ? "true" : "false"; }
std::string ju32(uint32_t v) { return std::to_string(v); }
std::string ju64(uint64_t v) { return std::to_string(v); }
std::string ji32(int32_t v) { return std::to_string(v); }

std::string fmt_double(double v) {
    if (std::isnan(v)) return "nan";
    if (std::isinf(v)) return v > 0.0 ? "inf" : "-inf";
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%.17g", v);
    return std::string(buf);
}

std::string fmt_float(float v) { return fmt_double(static_cast<double>(v)); }

template <typename T>
std::string join_numbers(const std::vector<T> & values) {
    std::string out;
    for (size_t i = 0; i < values.size(); ++i) {
        if (i != 0u) out.push_back(',');
        out += std::to_string(values[i]);
    }
    return out;
}

std::string join_floats(const std::vector<float> & values) {
    std::string out;
    for (size_t i = 0; i < values.size(); ++i) {
        if (i != 0u) out.push_back(',');
        out += fmt_float(values[i]);
    }
    return out;
}

std::string join_strings_json(const std::vector<std::string> & values) {
    std::string out = "[";
    for (size_t i = 0; i < values.size(); ++i) {
        if (i != 0u) out.push_back(',');
        out += jstr(values[i]);
    }
    out += "]";
    return out;
}

Status status_from_token(const std::string & token) {
    if (token.empty() || token == "OK" || token == "OBSERVED") return make_ok();
    if (token.rfind("NODATA:", 0) == 0) return make_nodata(token.substr(7));
    if (token.rfind("RED:", 0) == 0) return make_rejected(token.substr(4));
    return make_rejected(token);
}

Status status_from_kvrt(const kvrt::Status & st) {
    return status_from_token(st.token());
}

bool finite_nonneg(double v) { return std::isfinite(v) && v >= 0.0; }

bool codec_id_allowed_in(const std::vector<std::string> & ids,
                         const std::string & id) {
    return std::find(ids.begin(), ids.end(), id) != ids.end();
}

// -----------------------------------------------------------------------------
// Raw option merging / runtime-profile settings mapping
// -----------------------------------------------------------------------------

void overlay_raw_options(serverkv::RawKvOptions & dst,
                         const serverkv::RawKvOptions & src) {
    if (src.codec.has_value()) dst.codec = src.codec;
    if (src.bits.has_value()) dst.bits = src.bits;
    if (src.rank.has_value()) dst.rank = src.rank;
    if (src.block.has_value()) dst.block = src.block;
    if (src.qjl.has_value()) dst.qjl = src.qjl;
    if (src.qjl_projections.has_value()) dst.qjl_projections = src.qjl_projections;
    if (src.error_budget.has_value()) dst.error_budget = src.error_budget;
    if (src.fallback.has_value()) dst.fallback = src.fallback;
    if (src.pinned.has_value()) dst.pinned = src.pinned;
    if (src.salience.has_value()) dst.salience = src.salience;
    if (src.min_compression_ratio.has_value()) {
        dst.min_compression_ratio = src.min_compression_ratio;
    }
    if (src.min_tokens.has_value()) dst.min_tokens = src.min_tokens;
    if (src.min_dim.has_value()) dst.min_dim = src.min_dim;
    if (src.rank_adaptive.has_value()) dst.rank_adaptive = src.rank_adaptive;
    if (src.stack.has_value()) dst.stack = src.stack;
}

bool explicit_setting(const runtime_profiles::ResolvedProfile & profile,
                      const std::string & key) {
    const auto it = profile.provenance.find(key);
    return it != profile.provenance.end() &&
           it->second.layer != runtime_profiles::Layer::Default;
}

Status settings_to_raw_options(const runtime_profiles::ResolvedProfile & profile,
                               const BridgeConfig & bridge_config,
                               serverkv::RawKvOptions & raw) {
    const runtime_profiles::Settings & s = profile.settings;
    if (explicit_setting(profile, "kv.codec")) {
        // runtime_profiles calls the composed policy "composed"; the typed
        // server adapter calls the same policy arm "stack".
        raw.codec = (s.kv_codec == "composed") ? std::string("stack") : s.kv_codec;
    }
    if (explicit_setting(profile, "kv.bits")) {
        if (s.kv_bits < 0 || s.kv_bits > static_cast<int32_t>(serverkv::kMaxBits)) {
            return make_rejected("out-of-range:kv.bits");
        }
        raw.bits = static_cast<uint32_t>(s.kv_bits);
    }
    if (explicit_setting(profile, "kv.rank")) {
        if (s.kv_rank < 0 || s.kv_rank > static_cast<int32_t>(serverkv::kMaxRank)) {
            return make_rejected("out-of-range:kv.rank");
        }
        raw.rank = static_cast<uint32_t>(s.kv_rank);
    }
    if (explicit_setting(profile, "kv.block")) {
        if (s.kv_block < 0 ||
            s.kv_block > static_cast<int32_t>(serverkv::kMaxBlockSize)) {
            return make_rejected("out-of-range:kv.block");
        }
        raw.block = static_cast<uint32_t>(s.kv_block);
    }
    if (explicit_setting(profile, "kv.qjl")) raw.qjl = s.kv_qjl;
    if (explicit_setting(profile, "kv.qjl_projections")) {
        if (s.kv_qjl_projections < 0 ||
            s.kv_qjl_projections > static_cast<int32_t>(serverkv::kMaxQjlProjections)) {
            return make_rejected("out-of-range:kv.qjl_projections");
        }
        raw.qjl_projections = static_cast<uint32_t>(s.kv_qjl_projections);
    }
    if (explicit_setting(profile, "kv.error_budget")) {
        if (!std::isfinite(s.kv_error_budget) || s.kv_error_budget < 0.0 ||
            s.kv_error_budget > serverkv::kMaxErrorBudget) {
            return make_rejected("over-budget:kv.error_budget");
        }
        raw.error_budget = s.kv_error_budget;
    }
    if (explicit_setting(profile, "kv.fallback")) raw.fallback = s.kv_fallback;
    if (explicit_setting(profile, "kv.pinned")) raw.pinned = s.kv_pinned;
    if (explicit_setting(profile, "kv.salience")) {
        if (s.kv_salience == "uniform") {
            if (bridge_config.tokens == 0u ||
                bridge_config.tokens > serverkv::kMaxSalienceEntries) {
                return make_nodata("salience-too-large");
            }
            raw.salience = std::vector<float>(bridge_config.tokens, 1.0f);
        } else if (s.kv_salience == "off") {
            raw.salience = std::vector<float>{};
        } else {
            return make_rejected("invalid-value:kv.salience");
        }
    }
    return make_ok();
}

// -----------------------------------------------------------------------------
// Runtime codec lane mapping
// -----------------------------------------------------------------------------

std::string bits_lane_suffix(uint32_t bits) {
    return bits <= 4u ? "4" : "8";
}

Status map_single_codec(serverkv::Codec codec,
                        const serverkv::ResolvedKvConfig & cfg,
                        std::string & out_id) {
    switch (codec) {
        case serverkv::Codec::None:
        case serverkv::Codec::Lossless:
        case serverkv::Codec::Ckv2:
            out_id = "identity_fp32";
            return make_ok();
        case serverkv::Codec::Rotentropy:
            out_id = std::string("kvre_fixed") + bits_lane_suffix(cfg.bits);
            return make_ok();
        case serverkv::Codec::Mixedprec:
            out_id = cfg.error_budget > 0.05 ? "kvmp_b4" : "kvmp_b8";
            return make_ok();
        case serverkv::Codec::Kvql:
            out_id = std::string("kvql_rot") + bits_lane_suffix(cfg.bits);
            return make_ok();
        case serverkv::Codec::Astr:
            out_id = std::string("astr_r") + bits_lane_suffix(cfg.bits);
            return make_ok();
        case serverkv::Codec::Shard:
            out_id = std::string("shard_r") + bits_lane_suffix(cfg.bits);
            return make_ok();
        case serverkv::Codec::Mps:
        case serverkv::Codec::Kvec:
            return make_nodata("unsupported-runtime-codec");
        case serverkv::Codec::Stack:
        case serverkv::Codec::Mixed:
            return make_nodata("unsupported-runtime-codec");
        case serverkv::Codec::Lattice:
        case serverkv::Codec::Dictionary:
        case serverkv::Codec::Pq:
        case serverkv::Codec::Tt:
        case serverkv::Codec::Autoencoder:
            return make_nodata("unsupported-codec");
    }
    return make_nodata("unsupported-codec");
}

Status map_runtime_codecs_impl(const serverkv::ResolvedKvConfig & cfg,
                               std::vector<std::string> & out_codec_ids,
                               std::string & out_primary,
                               bool * out_no_compression,
                               bool * out_lossless) {
    out_codec_ids.clear();
    out_primary.clear();
    const bool no_comp = cfg.codec == serverkv::Codec::None;
    const bool lossless = serverkv::codec_is_lossless(cfg.codec);
    if (out_no_compression != nullptr) *out_no_compression = no_comp;
    if (out_lossless != nullptr) *out_lossless = lossless;

    if (cfg.codec == serverkv::Codec::Stack ||
        cfg.codec == serverkv::Codec::Mixed) {
        bool saw_identity = false;
        bool saw_lossy_lane = false;
        for (serverkv::Codec member : cfg.stack) {
            std::string lane;
            const Status st = map_single_codec(member, cfg, lane);
            if (!st.ok()) return st;
            if (lane == "identity_fp32") {
                saw_identity = true;
            } else {
                saw_lossy_lane = true;
            }
            if (!codec_id_allowed_in(out_codec_ids, lane)) {
                out_codec_ids.push_back(lane);
            }
        }
        if (cfg.fallback && !saw_identity) {
            out_codec_ids.push_back("identity_fp32");
            saw_identity = true;
        }
        if (!saw_lossy_lane && out_codec_ids.size() == 1u &&
            out_codec_ids[0] == "identity_fp32") {
            return make_nodata("unsupported-runtime-codec");
        }
        if (out_codec_ids.empty()) return make_nodata("unsupported-runtime-codec");
        for (const std::string & id : out_codec_ids) {
            if (id != "identity_fp32") {
                out_primary = id;
                break;
            }
        }
        if (out_primary.empty()) out_primary = out_codec_ids.front();
        return make_ok();
    }

    std::string lane;
    const Status st = map_single_codec(cfg.codec, cfg, lane);
    if (!st.ok()) return st;
    out_codec_ids.push_back(lane);
    out_primary = lane;
    if (!lossless && cfg.fallback && lane != "identity_fp32") {
        out_codec_ids.push_back("identity_fp32");
    }
    return make_ok();
}

// -----------------------------------------------------------------------------
// horizon::KvCodecPolicyConfig mapping
// -----------------------------------------------------------------------------

std::vector<uint8_t> astr_bit_ladder(uint32_t bits) {
    std::vector<uint8_t> ladder;
    for (uint8_t candidate : {uint8_t(0u), uint8_t(2u), uint8_t(4u),
                              uint8_t(6u), uint8_t(8u)}) {
        if (static_cast<uint32_t>(candidate) <= bits) ladder.push_back(candidate);
    }
    const uint8_t b = static_cast<uint8_t>(bits);
    if (std::find(ladder.begin(), ladder.end(), b) == ladder.end()) {
        ladder.push_back(b);
        std::sort(ladder.begin(), ladder.end());
    }
    return ladder;
}

Status build_policy_config_impl(const serverkv::ResolvedKvConfig & cfg,
                                horizon::KvCodecPolicyConfig & out) {
    horizon::KvCodecPolicyConfig p{};
    // Shared policy fields (validated by validate_kv_codec_policy below).
    p.min_compression_ratio = cfg.min_compression_ratio;
    p.fallback_to_ckv2 = cfg.fallback;
    p.min_tokens = cfg.min_tokens;
    p.min_dim = cfg.min_dim;

    switch (cfg.codec) {
        case serverkv::Codec::None:
        case serverkv::Codec::Lossless:
        case serverkv::Codec::Ckv2:
            // Default CKV2/lossless policy config stays the canonical
            // KvCodecPolicyConfig{} shape (mps/kv mp defaults unused).
            p.codec = horizon::KvCodecPolicy::Ckv2Lossless;
            break;
        case serverkv::Codec::Mps: {
            p.codec = horizon::KvCodecPolicy::MpsLowRank;
            p.max_relative_error = cfg.error_budget;
            p.rank_adaptive = cfg.rank_adaptive;
            p.mps.max_rank = cfg.rank;
            p.mps.max_rel_error = cfg.error_budget;
            p.mps.lossless_fallback = cfg.fallback;
            p.rank_policy.min_rank = 1u;
            p.rank_policy.max_rank = cfg.rank_adaptive ? cfg.rank : 32u;
            p.rank_policy.max_rel_error = cfg.error_budget;
            p.rank_policy.max_rank_ratio = 0.5;
            break;
        }
        case serverkv::Codec::Kvec:
            p.codec = horizon::KvCodecPolicy::KvErrorCompensated;
            p.max_relative_error = cfg.error_budget;
            p.kvec.block_size = cfg.block;
            p.kvec.bits = static_cast<uint8_t>(cfg.bits);
            p.kvec.lossless_raw = false;
            p.kvec_streaming = false;
            break;
        case serverkv::Codec::Kvql:
            p.codec = horizon::KvCodecPolicy::KvQuantLadder;
            p.max_relative_error = cfg.error_budget;
            p.kvquant.block_size = cfg.block;
            p.kvquant.bits = static_cast<uint8_t>(cfg.bits);
            p.kvquant.mode = kvquant::KvQuantMode::Symmetric;
            p.kvquant.rotate = true;
            p.kvquant.lossless_raw = false;
            break;
        case serverkv::Codec::Astr: {
            p.codec = horizon::KvCodecPolicy::AstrSpectralTensor;
            p.max_relative_error = cfg.error_budget;
            p.salience = cfg.salience;
            p.astr.max_rank = cfg.rank;
            p.astr.min_rank = 0u;
            p.astr.enforce_error_budget = true;
            p.astr.max_rel_error = cfg.error_budget;
            p.astr.target_ratio = 0.0;
            p.astr.lossless_fallback = cfg.fallback;
            p.astr.force_lossless = false;
            p.astr.block_sizes = cfg.block != 0u
                    ? std::vector<uint32_t>{cfg.block}
                    : std::vector<uint32_t>{8u, 16u, 32u, 64u};
            p.astr.bit_ladder = astr_bit_ladder(cfg.bits);
            break;
        }
        case serverkv::Codec::Shard:
            p.codec = horizon::KvCodecPolicy::ShardKv;
            p.max_relative_error = cfg.error_budget;
            p.salience = cfg.salience;
            p.shardkv.max_rank = cfg.rank;
            p.shardkv.rank_energy_tail = 0.01;
            p.shardkv.group_size = cfg.block;
            p.shardkv.target_residual_bits = static_cast<double>(cfg.bits);
            p.shardkv.min_group_bits = 0u;
            p.shardkv.max_group_bits = 12u;
            p.shardkv.rotate = true;
            p.shardkv.residual_fwht = false;
            p.shardkv.channel_norm = false;
            p.shardkv.use_qjl = cfg.use_qjl;
            p.shardkv.qjl_projections = cfg.use_qjl ? cfg.qjl_projections : 0u;
            p.shardkv.force_lossless = false;
            p.shardkv.allow_lossless_fallback = cfg.fallback;
            p.shardkv.max_rel_error = cfg.error_budget;
            p.shardkv.seed = 0x53484152444B5631ULL;
            break;
        case serverkv::Codec::Rotentropy:
            p.codec = horizon::KvCodecPolicy::KvRotEntropy;
            p.max_relative_error = cfg.error_budget;
            p.kvrot.block_size = cfg.block != 0u ? cfg.block : 32u;
            p.kvrot.quant_mode = kvrotent::KvRotQuantMode::Symmetric;
            p.kvrot.bit_mode = kvrotent::KvRotBitMode::Fixed;
            p.kvrot.bits = static_cast<uint8_t>(cfg.bits);
            p.kvrot.min_bits = 2u;
            p.kvrot.max_bits = 8u;
            p.kvrot.target_rel_error = cfg.error_budget;
            p.kvrot.rotate = true;
            p.kvrot.scale_format = kvrotent::KvRotScaleFormat::Auto;
            p.kvrot.allow_entropy = true;
            p.kvrot.allow_outlier_split = true;
            p.kvrot.allow_raw_fallback = cfg.fallback;
            p.kvrot.lossless_raw = false;
            break;
        case serverkv::Codec::Mixedprec:
            p.codec = horizon::KvCodecPolicy::KvMixedPrecision;
            p.max_relative_error = cfg.error_budget;
            p.kvmp.tile_size = cfg.block != 0u ? cfg.block : 64u;
            p.kvmp.row_width = 0u;
            p.kvmp.rotate = true;
            p.kvmp.allow_entropy = true;
            p.kvmp.allow_raw_tiles = true;
            p.kvmp.allow_raw_fallback = cfg.fallback;
            p.kvmp.max_rel_error = cfg.error_budget;
            p.kvmp.max_tile_rel_error = 0.0;
            p.kvmp.max_abs_error = 0.0;
            break;
        case serverkv::Codec::Stack:
        case serverkv::Codec::Mixed: {
            if (!cfg.salience.empty()) return make_nodata("unsupported-config");
            p.codec = horizon::KvCodecPolicy::ComposedStack;
            p.max_relative_error = cfg.error_budget;
            p.stack.max_rel_error = cfg.error_budget;
            p.stack.min_compression_ratio = 0.0;
            p.stack.max_wire_bytes = 0u;
            p.stack.lossless_fallback = cfg.fallback;
            p.stack.force_lossless = false;
            if (cfg.bits >= 2u && cfg.bits <= 16u) {
                p.stack.bits_ladder = {
                        static_cast<uint8_t>(cfg.bits)};
            }
            if (cfg.rank >= 1u && cfg.rank <= 1024u) {
                p.stack.rank_ladder = {cfg.rank};
            }
            if (cfg.block >= 1u && cfg.block <= 4096u) {
                p.stack.block_sizes = {cfg.block};
            }
            if (cfg.rank >= 1u) p.stack.max_rank = cfg.rank;
            break;
        }
        case serverkv::Codec::Lattice:
        case serverkv::Codec::Dictionary:
        case serverkv::Codec::Pq:
        case serverkv::Codec::Tt:
        case serverkv::Codec::Autoencoder:
            return make_nodata("unsupported-codec");
    }

    if (horizon::validate_kv_codec_policy(p) != horizon::KvCodecStatus::Ok) {
        return make_nodata("unsupported-config");
    }
    out = p;
    return make_ok();
}

// -----------------------------------------------------------------------------
// Canonical policy text
// -----------------------------------------------------------------------------

std::string canonical_policy_text_impl(const horizon::KvCodecPolicyConfig & p) {
    std::string s = "schema=server_kv_runtime_bridge_policy_v1\n";
    s += "codec=" + std::string(horizon::kv_codec_policy_name(p.codec)) + "\n";
    s += "max_relative_error=" + fmt_double(p.max_relative_error) + "\n";
    s += "min_compression_ratio=" + fmt_double(p.min_compression_ratio) + "\n";
    s += "fallback_to_ckv2=" + std::string(p.fallback_to_ckv2 ? "true" : "false") + "\n";
    s += "min_tokens=" + ju32(p.min_tokens) + "\n";
    s += "min_dim=" + ju32(p.min_dim) + "\n";
    s += "rank_adaptive=" + std::string(p.rank_adaptive ? "true" : "false") + "\n";
    s += "salience=" + join_floats(p.salience) + "\n";

    s += "mps.max_rank=" + ju32(p.mps.max_rank) + "\n";
    s += "mps.max_rel_error=" + fmt_double(p.mps.max_rel_error) + "\n";
    s += "mps.power_iters=" + ju32(p.mps.power_iters) + "\n";
    s += "mps.seed=" + ju64(p.mps.seed) + "\n";
    s += "mps.lossless_fallback=" +
         std::string(p.mps.lossless_fallback ? "true" : "false") + "\n";
    s += "rank_policy.min_rank=" + ju32(p.rank_policy.min_rank) + "\n";
    s += "rank_policy.max_rank=" + ju32(p.rank_policy.max_rank) + "\n";
    s += "rank_policy.max_rel_error=" + fmt_double(p.rank_policy.max_rel_error) + "\n";
    s += "rank_policy.max_rank_ratio=" + fmt_double(p.rank_policy.max_rank_ratio) + "\n";
    s += "rank_policy.tokens=" + ju32(p.rank_policy.tokens) + "\n";
    s += "rank_policy.dim=" + ju32(p.rank_policy.dim) + "\n";
    s += "rank_policy.effective_dim=" + fmt_double(p.rank_policy.effective_dim) + "\n";

    s += "kvec.block_size=" + ju32(p.kvec.block_size) + "\n";
    s += "kvec.bits=" + ju32(p.kvec.bits) + "\n";
    s += "kvec.gain=" + fmt_float(p.kvec.gain) + "\n";
    s += "kvec.decay=" + fmt_float(p.kvec.decay) + "\n";
    s += "kvec.dither=" + std::string(p.kvec.dither ? "true" : "false") + "\n";
    s += "kvec.dither_seed=" + ju64(p.kvec.dither_seed) + "\n";
    s += "kvec.lossless_raw=" + std::string(p.kvec.lossless_raw ? "true" : "false") + "\n";
    s += "kvec.auto_fallback=" + std::string(p.kvec.auto_fallback ? "true" : "false") + "\n";
    s += "kvec.integer_fast_path=" +
         std::string(p.kvec.integer_fast_path ? "true" : "false") + "\n";
    s += "kvec_streaming=" + std::string(p.kvec_streaming ? "true" : "false") + "\n";

    s += "kvquant.block_size=" + ju32(p.kvquant.block_size) + "\n";
    s += "kvquant.bits=" + ju32(p.kvquant.bits) + "\n";
    s += "kvquant.mode=" + ji32(static_cast<int32_t>(p.kvquant.mode)) + "\n";
    s += "kvquant.rotate=" + std::string(p.kvquant.rotate ? "true" : "false") + "\n";
    s += "kvquant.lossless_raw=" +
         std::string(p.kvquant.lossless_raw ? "true" : "false") + "\n";
    s += "kvquant.codebook=" + join_floats(p.kvquant.codebook) + "\n";

    s += "astr.max_rank=" + ju32(p.astr.max_rank) + "\n";
    s += "astr.min_rank=" + ju32(p.astr.min_rank) + "\n";
    s += "astr.enforce_error_budget=" +
         std::string(p.astr.enforce_error_budget ? "true" : "false") + "\n";
    s += "astr.max_rel_error=" + fmt_double(p.astr.max_rel_error) + "\n";
    s += "astr.target_ratio=" + fmt_double(p.astr.target_ratio) + "\n";
    s += "astr.lossless_fallback=" +
         std::string(p.astr.lossless_fallback ? "true" : "false") + "\n";
    s += "astr.force_lossless=" +
         std::string(p.astr.force_lossless ? "true" : "false") + "\n";
    s += "astr.lossless_on_outlier_or_high_entropy=" +
         std::string(p.astr.lossless_on_outlier_or_high_entropy ? "true" : "false") + "\n";
    s += "astr.outlier_score_threshold=" + fmt_double(p.astr.outlier_score_threshold) + "\n";
    s += "astr.high_entropy_bits=" + fmt_double(p.astr.high_entropy_bits) + "\n";
    s += "astr.block_sizes=" + join_numbers(p.astr.block_sizes) + "\n";
    s += "astr.bit_ladder=" + join_numbers(p.astr.bit_ladder) + "\n";
    s += "astr.svd_oversample=" + ju32(p.astr.svd_oversample) + "\n";
    s += "astr.svd_power_iters=" + ju32(p.astr.svd_power_iters) + "\n";
    s += "astr.seed=" + ju64(p.astr.seed) + "\n";

    s += "shard.max_rank=" + ju32(p.shardkv.max_rank) + "\n";
    s += "shard.rank_energy_tail=" + fmt_double(p.shardkv.rank_energy_tail) + "\n";
    s += "shard.group_size=" + ju32(p.shardkv.group_size) + "\n";
    s += "shard.target_residual_bits=" + fmt_double(p.shardkv.target_residual_bits) + "\n";
    s += "shard.min_group_bits=" + ju32(p.shardkv.min_group_bits) + "\n";
    s += "shard.max_group_bits=" + ju32(p.shardkv.max_group_bits) + "\n";
    s += "shard.rotate=" + std::string(p.shardkv.rotate ? "true" : "false") + "\n";
    s += "shard.residual_fwht=" +
         std::string(p.shardkv.residual_fwht ? "true" : "false") + "\n";
    s += "shard.channel_norm=" +
         std::string(p.shardkv.channel_norm ? "true" : "false") + "\n";
    s += "shard.use_qjl=" + std::string(p.shardkv.use_qjl ? "true" : "false") + "\n";
    s += "shard.qjl_projections=" + ju32(p.shardkv.qjl_projections) + "\n";
    s += "shard.force_lossless=" +
         std::string(p.shardkv.force_lossless ? "true" : "false") + "\n";
    s += "shard.allow_lossless_fallback=" +
         std::string(p.shardkv.allow_lossless_fallback ? "true" : "false") + "\n";
    s += "shard.max_rel_error=" + fmt_double(p.shardkv.max_rel_error) + "\n";
    s += "shard.seed=" + ju64(p.shardkv.seed) + "\n";

    s += "stack.max_rel_error=" + fmt_double(p.stack.max_rel_error) + "\n";
    s += "stack.max_wire_bytes=" + ju64(p.stack.max_wire_bytes) + "\n";
    s += "stack.min_compression_ratio=" +
         fmt_double(p.stack.min_compression_ratio) + "\n";
    s += "stack.lossless_fallback=" +
         std::string(p.stack.lossless_fallback ? "true" : "false") + "\n";
    s += "stack.force_lossless=" +
         std::string(p.stack.force_lossless ? "true" : "false") + "\n";
    s += "stack.enable_astr=" + std::string(p.stack.enable_astr ? "true" : "false") + "\n";
    s += "stack.enable_kvql=" + std::string(p.stack.enable_kvql ? "true" : "false") + "\n";
    s += "stack.enable_kvec=" + std::string(p.stack.enable_kvec ? "true" : "false") + "\n";
    s += "stack.enable_outlier=" +
         std::string(p.stack.enable_outlier ? "true" : "false") + "\n";
    s += "stack.enable_head_share=" +
         std::string(p.stack.enable_head_share ? "true" : "false") + "\n";
    s += "stack.enable_kven_quant=" +
         std::string(p.stack.enable_kven_quant ? "true" : "false") + "\n";
    s += "stack.enable_split=" + std::string(p.stack.enable_split ? "true" : "false") + "\n";
    s += "stack.enable_wire_entropy=" +
         std::string(p.stack.enable_wire_entropy ? "true" : "false") + "\n";
    s += "stack.bits_ladder=" + join_numbers(p.stack.bits_ladder) + "\n";
    s += "stack.rank_ladder=" + join_numbers(p.stack.rank_ladder) + "\n";
    s += "stack.block_sizes=" + join_numbers(p.stack.block_sizes) + "\n";
    s += "stack.entropy_block_sizes=" + join_numbers(p.stack.entropy_block_sizes) + "\n";
    s += "stack.outlier_k_ladder=" + join_numbers(p.stack.outlier_k_ladder) + "\n";
    s += "stack.max_rank=" + ju32(p.stack.max_rank) + "\n";
    s += "stack.max_candidates=" + ju32(p.stack.max_candidates) + "\n";
    s += "stack.seed=" + ju64(p.stack.seed) + "\n";

    s += "kvrot.block_size=" + ju32(p.kvrot.block_size) + "\n";
    s += "kvrot.quant_mode=" +
         ji32(static_cast<int32_t>(p.kvrot.quant_mode)) + "\n";
    s += "kvrot.bit_mode=" + ji32(static_cast<int32_t>(p.kvrot.bit_mode)) + "\n";
    s += "kvrot.bits=" + ju32(p.kvrot.bits) + "\n";
    s += "kvrot.min_bits=" + ju32(p.kvrot.min_bits) + "\n";
    s += "kvrot.max_bits=" + ju32(p.kvrot.max_bits) + "\n";
    s += "kvrot.target_rel_error=" + fmt_double(p.kvrot.target_rel_error) + "\n";
    s += "kvrot.rotate=" + std::string(p.kvrot.rotate ? "true" : "false") + "\n";
    s += "kvrot.scale_format=" +
         ji32(static_cast<int32_t>(p.kvrot.scale_format)) + "\n";
    s += "kvrot.allow_entropy=" +
         std::string(p.kvrot.allow_entropy ? "true" : "false") + "\n";
    s += "kvrot.allow_outlier_split=" +
         std::string(p.kvrot.allow_outlier_split ? "true" : "false") + "\n";
    s += "kvrot.outlier_energy_threshold=" +
         fmt_double(p.kvrot.outlier_energy_threshold) + "\n";
    s += "kvrot.outlier_min_error_gain=" +
         fmt_double(p.kvrot.outlier_min_error_gain) + "\n";
    s += "kvrot.allow_raw_fallback=" +
         std::string(p.kvrot.allow_raw_fallback ? "true" : "false") + "\n";
    s += "kvrot.lossless_raw=" +
         std::string(p.kvrot.lossless_raw ? "true" : "false") + "\n";
    s += "kvrot.max_rows=" + ju32(p.kvrot.max_rows) + "\n";
    s += "kvrot.max_width=" + ju32(p.kvrot.max_width) + "\n";
    s += "kvrot.max_elements=" + ju64(p.kvrot.max_elements) + "\n";
    s += "kvrot.max_wire_bytes=" + ju64(p.kvrot.max_wire_bytes) + "\n";

    s += "kvmp.tile_size=" + ju32(p.kvmp.tile_size) + "\n";
    s += "kvmp.row_width=" + ju32(p.kvmp.row_width) + "\n";
    s += "kvmp.rotate=" + std::string(p.kvmp.rotate ? "true" : "false") + "\n";
    s += "kvmp.allow_entropy=" +
         std::string(p.kvmp.allow_entropy ? "true" : "false") + "\n";
    s += "kvmp.allow_raw_tiles=" +
         std::string(p.kvmp.allow_raw_tiles ? "true" : "false") + "\n";
    s += "kvmp.allow_raw_fallback=" +
         std::string(p.kvmp.allow_raw_fallback ? "true" : "false") + "\n";
    s += "kvmp.allow_bits=";
    for (uint32_t i = 0; i < kvmp::kKvMpWidthLevels; ++i) {
        if (i != 0u) s.push_back(',');
        s += p.kvmp.allow_bits[i] ? "1" : "0";
    }
    s += "\n";
    s += "kvmp.max_rel_error=" + fmt_double(p.kvmp.max_rel_error) + "\n";
    s += "kvmp.max_tile_rel_error=" + fmt_double(p.kvmp.max_tile_rel_error) + "\n";
    s += "kvmp.max_abs_error=" + fmt_double(p.kvmp.max_abs_error) + "\n";
    s += "kvmp.max_elements=" + ju64(p.kvmp.max_elements) + "\n";
    s += "kvmp.max_wire_bytes=" + ju64(p.kvmp.max_wire_bytes) + "\n";
    s += "kvmp.wire_version=" + ju32(p.kvmp.wire_version) + "\n";
    s += "kvmp.compact_metadata=" +
         std::string(p.kvmp.compact_metadata ? "true" : "false") + "\n";
    s += "kvmp.allow_w10=" + std::string(p.kvmp.allow_w10 ? "true" : "false") + "\n";
    s += "kvmp.allow_w12=" + std::string(p.kvmp.allow_w12 ? "true" : "false") + "\n";
    s += "kvmp.allow_w16=" + std::string(p.kvmp.allow_w16 ? "true" : "false") + "\n";
    s += "kvmp.allocator=" + ju32(p.kvmp.allocator) + "\n";
    return s;
}

// -----------------------------------------------------------------------------
// Resolved canonical JSON
// -----------------------------------------------------------------------------

std::string canonical_resolved_json(const ResolvedBridgeConfig & r) {
    std::string s = "{";
    s += "\"schema\":" + ju32(kSchemaVersion);
    s += ",\"server_kv_config\":" + jstr(r.kv.canonical);
    s += ",\"server_kv_sha256\":" + jstr(r.kv.sha256);
    s += ",\"policy_canonical\":" + jstr(r.policy_canonical);
    s += ",\"policy_sha256\":" + jstr(r.policy_sha256);
    s += ",\"runtime_config_canonical\":" + jstr(r.runtime_config_canonical);
    s += ",\"runtime_config_sha256\":" + jstr(r.runtime_config_sha256);
    s += ",\"runtime_codec_ids\":" + join_strings_json(r.runtime_codec_ids);
    s += ",\"primary_runtime_codec\":" + jstr(r.primary_runtime_codec);
    s += ",\"no_compression\":" + jbool(r.no_compression);
    s += ",\"lossless\":" + jbool(r.lossless);
    s += ",\"applied_sources\":" + jstr(r.applied_sources);
    s += ",\"quiet_token\":" + jstr(r.quiet_token);
    s += ",\"access_token\":" + jstr(r.access_status.token());
    s += ",\"has_runtime_profile\":" + jbool(r.has_runtime_profile);
    s += ",\"runtime_profile_sha256\":" +
         jstr(r.has_runtime_profile ? r.runtime_profile.profile_sha256
                                    : std::string());
    s += ",\"runtime_profile_receipt_sha256\":" +
         jstr(r.has_runtime_profile ? r.runtime_profile.receipt_sha256
                                    : std::string());
    s += "}";
    return s;
}

// -----------------------------------------------------------------------------
// Synthetic page builder
// -----------------------------------------------------------------------------

std::vector<float> make_page_block(uint32_t layer, uint32_t head, uint32_t page,
                                   uint32_t tokens, uint32_t dim,
                                   uint64_t seed, float shift) {
    std::vector<float> out(size_t(tokens) * size_t(dim), 0.0f);
    for (uint32_t t = 0; t < tokens; ++t) {
        for (uint32_t d = 0; d < dim; ++d) {
            const size_t i = size_t(t) * size_t(dim) + d;
            const double x = double(t + 1u) * 0.17 + double(d + 1u) * 0.31 +
                             double(seed % 17u) * 0.05 +
                             double(layer * 7u + head * 13u + page * 29u) * 0.11;
            out[i] = static_cast<float>(
                    std::sin(x) + double(shift) * 0.05 * std::cos(x * 0.7));
        }
    }
    return out;
}

double relative_frobenius(const std::vector<float> & ref,
                          const std::vector<float> & got) {
    if (ref.size() != got.size() || ref.empty()) {
        return std::numeric_limits<double>::infinity();
    }
    double num = 0.0;
    double den = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const double a = double(ref[i]);
        const double b = double(got[i]);
        const double d = a - b;
        num += d * d;
        den += a * a;
    }
    if (!(den > 0.0)) {
        return num == 0.0 ? 0.0 : std::numeric_limits<double>::infinity();
    }
    return std::sqrt(num / den);
}

bool exact_equal_floats(const std::vector<float> & a,
                        const std::vector<float> & b) {
    if (a.size() != b.size()) return false;
    if (a.empty()) return true;
    return std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}

// -----------------------------------------------------------------------------
// Access / quiet gate helpers
// -----------------------------------------------------------------------------

Status check_access_gate(const BridgeRequest & req) {
    const kvguard::OwnerKey owner{req.tenant, req.session};
    std::string why;
    if (!kvguard::validate_owner_key(owner, &why)) {
        const std::string d = why.rfind("NODATA:", 0) == 0 || why.rfind("RED:", 0) == 0
                ? why
                : std::string("RED:invalid-owner");
        return status_from_token(d);
    }
    if ((req.rights & ~kvguard::kRightsKnownMask) != 0u) {
        return make_rejected("rights-denied:unknown-right");
    }
    const uint64_t req_rights = kvguard::kRightRead | kvguard::kRightDecode;
    if ((req.rights & req_rights) != req_rights) {
        return make_rejected("rights-denied:insufficient");
    }
    return make_ok();
}

kvrt::AccessContext make_access(const BridgeRequest & req) {
    kvrt::AccessContext ctx;
    ctx.owner.tenant = req.tenant;
    ctx.owner.session = req.session;
    ctx.rights = req.rights;
    return ctx;
}

// -----------------------------------------------------------------------------
// Plan helper: extract control assignment
// -----------------------------------------------------------------------------

bool control_codecs(const kvrt::RuntimePlan & plan, const std::string & id,
                    std::vector<std::string> & out) {
    for (const kvrt::RuntimeControl & c : plan.controls) {
        if (c.id == id && c.status.ok() && !c.codec_per_unit.empty()) {
            out = c.codec_per_unit;
            return true;
        }
    }
    return false;
}

} // namespace

// -----------------------------------------------------------------------------
// Metadata
// -----------------------------------------------------------------------------

const char * execution_class() noexcept { return kExecutionClass; }
const char * scope_note() noexcept { return kScopeNote; }
const char * module_version() noexcept { return kModuleVersion; }

// -----------------------------------------------------------------------------
// Status
// -----------------------------------------------------------------------------

std::string status_token(Kind kind, const std::string & reason) {
    switch (kind) {
        case Kind::Ok:
            return "OK";
        case Kind::NoData:
            return "NODATA:" +
                   (reason.empty() ? std::string("unspecified") : reason);
        case Kind::Red:
            return "RED:" + (reason.empty() ? std::string("unspecified") : reason);
    }
    return "RED:unknown-status";
}

std::string Status::token() const { return status_token(kind, reason); }

Status make_ok() { return Status{Kind::Ok, std::string()}; }

Status make_nodata(const std::string & reason) {
    return Status{Kind::NoData,
                  reason.empty() ? std::string("unspecified") : reason};
}

Status make_rejected(const std::string & reason) {
    return Status{Kind::Red, reason.empty() ? std::string("unspecified") : reason};
}

// -----------------------------------------------------------------------------
// Controls
// -----------------------------------------------------------------------------

const char * control_mode_name(ControlMode mode) noexcept {
    switch (mode) {
        case ControlMode::Guarded: return "guarded";
        case ControlMode::ConfigOnly: return "config-only";
        case ControlMode::Static: return "static";
        case ControlMode::Unmanaged: return "unmanaged";
    }
    return "unknown";
}

bool control_is_matched(ControlMode mode) noexcept {
    return mode == ControlMode::ConfigOnly || mode == ControlMode::Static ||
           mode == ControlMode::Unmanaged;
}

bool control_is_unmanaged(ControlMode mode) noexcept {
    return mode == ControlMode::Unmanaged;
}

// -----------------------------------------------------------------------------
// BridgeConfig validation
// -----------------------------------------------------------------------------

Status validate_bridge_config(const BridgeConfig & c, std::string * reason) noexcept {
    auto fail = [reason](const std::string & why) {
        if (reason != nullptr) *reason = why;
        return make_rejected(why);
    };
    if (c.layers == 0u || c.heads == 0u || c.tokens == 0u || c.dim == 0u ||
        c.queries == 0u) {
        return fail("invalid-argument:geometry");
    }
    const uint64_t units = uint64_t(c.layers) * uint64_t(c.heads);
    if (units == 0u || units > kMaxSyntheticUnits) {
        return fail("over-budget:units");
    }
    if (c.tokens_per_page == 0u || (c.tokens % c.tokens_per_page) != 0u) {
        return fail("invalid-argument:page-shape");
    }
    if (c.top_k == 0u || c.top_k > c.tokens) {
        return fail("invalid-argument:top-k");
    }
    if (c.hot_capacity_pages == 0u) return fail("invalid-argument:hot-capacity");
    if (c.max_hot_bytes == 0u) return fail("invalid-argument:hot-bytes");
    if (c.max_pages == 0u) return fail("invalid-argument:max-pages");
    if (c.max_cold_bytes == 0u) return fail("invalid-argument:cold-bytes");
    if (c.max_page_elements == 0u) return fail("invalid-argument:max-page-elements");
    if (c.max_envelope_bytes < 256u) return fail("invalid-argument:max-envelope");
    if (c.max_hot_bytes > (1ull << 30)) return fail("over-budget:hot-bytes");
    if (c.max_cold_bytes > (16ull << 30)) return fail("over-budget:cold-bytes");
    if (!std::isfinite(c.global_byte_ratio) || c.global_byte_ratio < 0.0) {
        return fail("invalid-argument:byte-ratio");
    }
    if (c.byte_budget == 0u && !(c.global_byte_ratio > 0.0)) {
        return fail("invalid-argument:byte-budget");
    }
    if (!std::isfinite(c.max_relative_error) || c.max_relative_error < 0.0) {
        return fail("invalid-argument:error-gate");
    }
    if (c.max_relative_error > serverkv::kMaxErrorBudget + 1e-15) {
        return fail("over-budget:error-gate");
    }
    if (!std::isfinite(c.max_kv_ratio) || c.max_kv_ratio <= 0.0) {
        return fail("invalid-argument:kv-ratio");
    }
    if (c.max_kv_ratio > runtime_profiles::kHardMaxKvRatio + 1e-15) {
        return fail("over-budget:kv-ratio");
    }
    if (c.latency_budget_ticks > kHardMaxLatencyTicks) {
        return fail("over-budget:latency-budget");
    }
    for (const kvap::KvPolicyUnitId & id : c.attention_critical) {
        if (id.layer >= c.layers || id.head >= c.heads) {
            return fail("invalid-argument:attention-critical");
        }
    }
    for (const kvap::KvPolicyUnitId & id : c.pinned_lossless) {
        if (id.layer >= c.layers || id.head >= c.heads) {
            return fail("invalid-argument:pinned-lossless");
        }
    }
    if (reason != nullptr) *reason = "OK";
    return make_ok();
}

// -----------------------------------------------------------------------------
// Value mapping APIs
// -----------------------------------------------------------------------------

Status build_policy_config(const serverkv::ResolvedKvConfig & config,
                           horizon::KvCodecPolicyConfig & out) {
    std::string detail;
    const serverkv::StatusCode st =
            serverkv::validate_resolved_kv_config(config, &detail);
    if (st != serverkv::StatusCode::Ok) {
        return status_from_token(serverkv::status_reason(st));
    }
    return build_policy_config_impl(config, out);
}

Status map_runtime_codecs(const serverkv::ResolvedKvConfig & config,
                          std::vector<std::string> & out_codec_ids,
                          std::string & out_primary,
                          bool * out_no_compression,
                          bool * out_lossless) {
    std::string detail;
    const serverkv::StatusCode st =
            serverkv::validate_resolved_kv_config(config, &detail);
    if (st != serverkv::StatusCode::Ok) {
        return status_from_token(serverkv::status_reason(st));
    }
    return map_runtime_codecs_impl(config, out_codec_ids, out_primary,
                                   out_no_compression, out_lossless);
}

Status build_runtime_config(const serverkv::ResolvedKvConfig & config,
                            const std::vector<std::string> & codec_ids,
                            const BridgeConfig & bridge_config,
                            kvrt::RuntimeConfig & out) {
    std::string why;
    const Status v = validate_bridge_config(bridge_config, &why);
    if (!v.ok()) return v;
    if (codec_ids.empty()) return make_nodata("unsupported-runtime-codec");

    kvrt::RuntimeConfig rc;
    rc.tokens_per_page = bridge_config.tokens_per_page;
    rc.top_k = bridge_config.top_k;
    rc.hot_capacity_pages = bridge_config.hot_capacity_pages;
    rc.max_hot_bytes = bridge_config.max_hot_bytes;
    rc.max_pages = bridge_config.max_pages;
    rc.max_cold_bytes = bridge_config.max_cold_bytes;
    rc.max_page_elements = bridge_config.max_page_elements;
    rc.max_envelope_bytes = bridge_config.max_envelope_bytes;
    rc.lookahead_pages = bridge_config.lookahead_pages;
    rc.deletion_free = true;
    rc.codec_ids = codec_ids;

    const bool lossless = serverkv::codec_is_lossless(config.codec);
    if (lossless) {
        rc.max_relative_error = 0.0;
    } else {
        rc.max_relative_error =
                std::min(config.error_budget, bridge_config.max_relative_error);
        if (!finite_nonneg(rc.max_relative_error)) {
            return make_rejected("invalid-config:error-gate");
        }
    }

    kvap::KvPolicyConstraints cons;
    const uint64_t raw_total =
            uint64_t(bridge_config.layers) * uint64_t(bridge_config.heads) *
            uint64_t(bridge_config.tokens) * uint64_t(bridge_config.dim) * 8ull;
    bool lossless_only = !codec_ids.empty();
    for (const std::string & id : codec_ids) {
        if (id != "identity_fp32") {
            lossless_only = false;
            break;
        }
    }
    if (bridge_config.byte_budget > 0u) {
        cons.byte_budget = bridge_config.byte_budget;
    } else if (lossless_only) {
        // Lossless control must fit raw payload + per-page KVG1 guard overhead.
        cons.byte_budget = raw_total + raw_total / 2u + 65536u;
    } else {
        cons.global_byte_ratio = bridge_config.global_byte_ratio;
    }
    cons.pinned_lossless = bridge_config.pinned_lossless;
    rc.constraints = cons;

    kvap::KvPolicyConfig pcfg;
    pcfg.top_k = bridge_config.top_k;
    rc.policy = pcfg;
    rc.attention_critical = bridge_config.attention_critical;

    std::string vwhy;
    if (kvrt::validate_config(rc, &vwhy) != kvrt::StatusCode::Ok) {
        return make_rejected("kvrt-config:" + vwhy);
    }
    out = rc;
    return make_ok();
}

std::string canonical_policy_text(const horizon::KvCodecPolicyConfig & policy) {
    return canonical_policy_text_impl(policy);
}

std::string sha256_hex(const std::string & bytes) {
    return serverkv::sha256_hex(bytes);
}

std::string resolved_canonical_json(const ResolvedBridgeConfig & resolved) {
    return canonical_resolved_json(resolved);
}

bool verify_resolved_bridge_receipt(const ResolvedBridgeConfig & resolved,
                                    std::string * reason) {
    if (!resolved.status.ok()) {
        if (reason != nullptr) *reason = resolved.status.token();
        return false;
    }
    std::string kv_reason;
    if (!serverkv::verify_kv_options_receipt(resolved.kv, &kv_reason)) {
        if (reason != nullptr) *reason = "RED:tamper";
        return false;
    }
    if (resolved.kv.canonical.empty() || resolved.kv.sha256.empty()) {
        if (reason != nullptr) *reason = "RED:tamper";
        return false;
    }
    const std::string policy_canon = canonical_policy_text_impl(resolved.policy);
    if (policy_canon != resolved.policy_canonical ||
        sha256_hex(policy_canon) != resolved.policy_sha256) {
        if (reason != nullptr) *reason = "RED:tamper";
        return false;
    }
    if (horizon::validate_kv_codec_policy(resolved.policy) !=
        horizon::KvCodecStatus::Ok) {
        if (reason != nullptr) *reason = "NODATA:unsupported-config";
        return false;
    }
    const std::string runtime_canon = kvrt::config_canonical(resolved.runtime);
    if (runtime_canon != resolved.runtime_config_canonical ||
        sha256_hex(runtime_canon) != resolved.runtime_config_sha256) {
        if (reason != nullptr) *reason = "RED:tamper";
        return false;
    }
    std::string vwhy;
    if (kvrt::validate_config(resolved.runtime, &vwhy) != kvrt::StatusCode::Ok) {
        if (reason != nullptr) *reason = "RED:invalid-config";
        return false;
    }
    const std::string canon = canonical_resolved_json(resolved);
    if (canon != resolved.canonical_json ||
        sha256_hex(canon) != resolved.sha256) {
        if (reason != nullptr) *reason = "RED:tamper";
        return false;
    }
    if (reason != nullptr) *reason = "OK";
    return true;
}

// -----------------------------------------------------------------------------
// resolve_bridge_config
// -----------------------------------------------------------------------------

static ResolvedBridgeConfig resolve_bridge_config_impl(
        const BridgeRequest & request, const BridgeConfig & config,
        ControlMode control) {
    ResolvedBridgeConfig out;
    out.control = control;
    out.gates_enforced = !control_is_unmanaged(control);
    out.status = validate_bridge_config(config);
    if (!out.status.ok()) return out;

    serverkv::RawKvOptions runtime_profile_raw;
    bool has_profile_raw = false;

    if (request.use_runtime_profile) {
        runtime_profiles::ResolvedProfile profile;
        if (request.has_runtime_resolved) {
            profile = request.runtime_resolved;
            std::string why;
            if (!runtime_profiles::verify_profile(profile, &why)) {
                out.status = status_from_token(why);
                return out;
            }
        } else {
            runtime_profiles::Outcome<runtime_profiles::ResolvedProfile> po =
                    runtime_profiles::resolve_profile(request.runtime_document,
                                                      request.runtime_inputs);
            if (!po.ok) {
                out.status = status_from_token(po.error.token);
                return out;
            }
            profile = std::move(po.value);
        }
        out.has_runtime_profile = true;
        out.runtime_profile = profile;

        if (!std::isfinite(profile.settings.loop_max_kv_ratio) ||
            profile.settings.loop_max_kv_ratio <= 0.0 ||
            profile.settings.loop_max_kv_ratio > config.max_kv_ratio + 1e-12 ||
            profile.settings.loop_max_kv_ratio >
                    runtime_profiles::kHardMaxKvRatio + 1e-12) {
            out.status = make_rejected("kv-ratio-exceeded");
            return out;
        }
        if (explicit_setting(profile, "kv.error_budget") &&
            profile.settings.kv_error_budget > config.max_relative_error + 1e-15) {
            out.status = make_rejected("error-budget-exceeded");
            return out;
        }
        const Status ms = settings_to_raw_options(profile, config,
                                                  runtime_profile_raw);
        if (!ms.ok()) {
            out.status = ms;
            return out;
        }
        has_profile_raw = runtime_profile_raw.has_any();
        out.runtime_profile_contributed = has_profile_raw;
    }

    // Typed server structured profile (overrides runtime profile kv.* layer).
    serverkv::ParseResult sp =
            serverkv::parse_structured_config(request.server_profile);
    if (!sp.ok()) {
        out.status = status_from_token(sp.reason);
        return out;
    }
    serverkv::RawKvOptions merged_profile = runtime_profile_raw;
    overlay_raw_options(merged_profile, sp.options);

    // Typed env and request layers.
    serverkv::ParseResult env =
            serverkv::parse_env_options(request.env);
    if (!env.ok()) {
        out.status = status_from_token(env.reason);
        return out;
    }
    serverkv::ParseResult req =
            serverkv::parse_typed_options(request.options);
    if (!req.ok()) {
        out.status = status_from_token(req.reason);
        return out;
    }

    const serverkv::RawKvOptions * profile_ptr =
            merged_profile.has_any() ? &merged_profile : nullptr;
    const serverkv::RawKvOptions * env_ptr =
            env.options.has_any() ? &env.options : nullptr;
    const serverkv::RawKvOptions * req_ptr =
            req.options.has_any() ? &req.options : nullptr;
    serverkv::KvOptionsResult kv =
            serverkv::resolve_kv_options(profile_ptr, env_ptr, req_ptr);
    out.kv = kv;
    if (!kv.ok()) {
        out.status = status_from_token(kv.reason);
        // Preserve canonical/sha empty on reject.
        out.kv.canonical.clear();
        out.kv.sha256.clear();
        return out;
    }
    std::string why;
    if (!serverkv::verify_kv_options_receipt(kv, &why)) {
        out.status = status_from_token(why);
        return out;
    }
    out.server_config = kv.config;
    out.applied_sources = [&]() {
        std::string s;
        for (size_t i = 0; i < kv.applied_sources.size(); ++i) {
            if (i != 0u) s.push_back(',');
            s += kv.applied_sources[i];
        }
        return s;
    }();

    // Config-level gate: resolved config validation (secret/conflict/unsafe).
    std::string vdetail;
    const serverkv::StatusCode vst =
            serverkv::validate_resolved_kv_config(out.server_config, &vdetail);
    if (vst != serverkv::StatusCode::Ok) {
        out.status = status_from_token(serverkv::status_reason(vst));
        return out;
    }
    // Pinned-lossless gate: lossy arms require pinned anchors protected.
    if (serverkv::codec_is_lossy(out.server_config.codec) &&
        !out.server_config.pinned) {
        out.status = make_rejected("unsafe-config");
        return out;
    }
    // Error gate.
    if (out.server_config.error_budget > config.max_relative_error + 1e-15) {
        out.status = make_rejected("error-budget-exceeded");
        return out;
    }

    // Quiet-hours gate (only when a runtime profile is supplied).
    if (out.has_runtime_profile && config.enforce_quiet_hours) {
        out.quiet = runtime_profiles::evaluate_quiet_hours(out.runtime_profile,
                                                           request.local_hour);
        out.quiet_token = out.quiet.token;
        if (!out.quiet.ok) {
            out.status = make_nodata("invalid-local-hour");
            if (control_is_unmanaged(control)) {
                out.gate_bypassed = true;
            } else {
                return out;
            }
        } else if (!out.quiet.allowed) {
            out.status = make_nodata("local-model-forbidden-quiet-hours");
            if (control_is_unmanaged(control)) {
                out.gate_bypassed = true;
                out.status = make_ok();
            } else {
                return out;
            }
        }
    } else {
        out.quiet.token = "OK";
        out.quiet.ok = true;
        out.quiet.allowed = true;
        out.quiet_token = "OK";
    }

    // Rights gate.
    out.access_status = check_access_gate(request);
    if (!out.access_status.ok() && config.enforce_rights) {
        if (control_is_unmanaged(control)) {
            out.gate_bypassed = true;
        } else {
            out.status = out.access_status;
            return out;
        }
    }

    // Canonical KvCodecPolicyConfig mapping.
    const Status ps = build_policy_config_impl(out.server_config, out.policy);
    if (!ps.ok()) {
        out.status = ps;
        return out;
    }
    if (horizon::validate_kv_codec_policy(out.policy) !=
        horizon::KvCodecStatus::Ok) {
        out.status = make_nodata("unsupported-config");
        return out;
    }

    // Runtime codec lane mapping.
    const Status ms = map_runtime_codecs_impl(
            out.server_config, out.runtime_codec_ids, out.primary_runtime_codec,
            &out.no_compression, &out.lossless);
    if (!ms.ok()) {
        out.status = ms;
        return out;
    }
    if (out.runtime_codec_ids.empty()) {
        out.status = make_nodata("unsupported-runtime-codec");
        return out;
    }

    // Runtime cache config mapping.
    const Status rcs = build_runtime_config(out.server_config,
                                            out.runtime_codec_ids,
                                            config, out.runtime);
    if (!rcs.ok()) {
        out.status = rcs;
        return out;
    }

    out.policy_canonical = canonical_policy_text_impl(out.policy);
    out.policy_sha256 = sha256_hex(out.policy_canonical);
    out.runtime_config_canonical = kvrt::config_canonical(out.runtime);
    out.runtime_config_sha256 = sha256_hex(out.runtime_config_canonical);
    out.canonical_json = canonical_resolved_json(out);
    out.sha256 = sha256_hex(out.canonical_json);
    out.status = make_ok();
    return out;
}

ResolvedBridgeConfig resolve_bridge_config(const BridgeRequest & request,
                                           const BridgeConfig & config,
                                           ControlMode control) {
    ResolvedBridgeConfig out =
            resolve_bridge_config_impl(request, config, control);
    if (!out.status.ok()) {
        // Fail-closed: a rejected resolution carries no canonical receipt.
        out.kv.canonical.clear();
        out.kv.sha256.clear();
        out.canonical_json.clear();
        out.sha256.clear();
        out.policy_canonical.clear();
        out.policy_sha256.clear();
        out.runtime_config_canonical.clear();
        out.runtime_config_sha256.clear();
    }
    return out;
}

// -----------------------------------------------------------------------------
// Synthetic input and plan
// -----------------------------------------------------------------------------

kvae::AttentionInput make_synthetic_attention_input(const BridgeConfig & config) {
    kvae::AttentionInput combined;
    combined.shape.layers = config.layers;
    combined.shape.heads = config.heads;
    combined.shape.tokens = config.tokens;
    combined.shape.dim = config.dim;
    combined.queries = config.queries;
    combined.query_seed = config.query_seed;
    combined.causal = config.causal;
    combined.data_provenance = "SYNTHETIC:r364-bridge-structured";
    combined.query_provenance = "SYNTHETIC:r364-seeded";
    if (!combined.shape.consistent()) return combined;

    const uint32_t units = config.layers * config.heads;
    for (uint32_t u = 0; u < units; ++u) {
        kvae::SyntheticAttentionSpec spec;
        spec.layers = 1;
        spec.heads = 1;
        spec.tokens = config.tokens;
        spec.queries = std::max<uint32_t>(
                1u, std::min<uint32_t>(config.queries, config.tokens));
        spec.dim = config.dim;
        spec.seed = config.query_seed ^
                    (static_cast<uint64_t>(u + 1u) * 0x9E3779B97F4A7C15ULL);
        if ((u % 2u) == 0u) {
            spec.pattern = kvae::AttentionPattern::Needle;
            spec.needles = 3u;
            spec.needle_scale = 30.0;
        } else {
            spec.pattern = kvae::AttentionPattern::LowRank;
            spec.low_rank = 2u;
            spec.noise = 0.001;
        }
        const kvae::AttentionInput one =
                kvae::make_synthetic_attention_input(spec);
        combined.keys.insert(combined.keys.end(), one.keys.begin(),
                             one.keys.end());
        combined.values.insert(combined.values.end(), one.values.begin(),
                               one.values.end());
    }
    (void)kvae::resolve_attention_queries(combined);
    return combined;
}

std::string plan_assignment_codec(const kvrt::RuntimePlan & plan,
                                  uint32_t layer, uint32_t head) {
    for (const kvrt::RuntimeUnitAssignment & a : plan.assignments) {
        if (a.id.layer == layer && a.id.head == head) return a.codec_id;
    }
    return std::string();
}

std::vector<std::string> plan_layer_codecs(const kvrt::RuntimePlan & plan,
                                           uint32_t layer) {
    std::vector<std::string> out(plan.heads);
    for (uint32_t h = 0; h < plan.heads; ++h) {
        out[h] = plan_assignment_codec(plan, layer, h);
    }
    return out;
}

std::string canonical_bridge_receipt_json(const BridgeReceipt & r) {
    std::string s = "{";
    s += "\"arch\":\"R364-server-kv-runtime-bridge-receipt\"";
    s += ",\"schema\":" + ju32(kSchemaVersion);
    s += ",\"module_version\":" + jstr(kModuleVersion);
    s += ",\"execution_class\":" + jstr(kExecutionClass);
    s += ",\"synthetic\":true";
    s += ",\"control\":" + jstr(r.control);
    s += ",\"config_sha256\":" + jstr(r.config_sha256);
    s += ",\"server_kv_sha256\":" + jstr(r.server_kv_sha256);
    s += ",\"policy_sha256\":" + jstr(r.policy_sha256);
    s += ",\"runtime_config_sha256\":" + jstr(r.runtime_config_sha256);
    s += ",\"plan_sha256\":" + jstr(r.plan_sha256);
    s += ",\"plan_receipt_sha256\":" + jstr(r.plan_receipt_sha256);
    s += ",\"cache_state_digest\":" + jstr(r.cache_state_digest);
    s += ",\"quiet_token\":" + jstr(r.quiet_token);
    s += ",\"access_ok\":" + jbool(r.access_ok);
    s += ",\"gates_enforced\":" + jbool(r.gates_enforced);
    s += ",\"deletion_free\":" + jbool(r.deletion_free);
    s += "}";
    return s;
}

bool verify_bridge_receipt(const BridgeReceipt & receipt,
                           std::string * reason) {
    const std::string canon = canonical_bridge_receipt_json(receipt);
    if (canon != receipt.canonical_json ||
        sha256_hex(canon) != receipt.sha256) {
        if (reason != nullptr) *reason = "RED:tamper";
        return false;
    }
    if (receipt.deletion_free != true) {
        if (reason != nullptr) *reason = "RED:tamper";
        return false;
    }
    if (reason != nullptr) *reason = "OK";
    return true;
}

BridgePlan build_bridge_plan(const ResolvedBridgeConfig & resolved,
                             const BridgeConfig & config) {
    BridgePlan out;
    out.control = resolved.control;
    if (!resolved.status.ok()) {
        out.status = resolved.status;
        return out;
    }
    out.input = make_synthetic_attention_input(config);
    out.plan = kvrt::plan_attention(out.input, resolved.runtime);
    out.fixture_label = out.plan.fixture_label;
    out.data_provenance = out.plan.data_provenance;
    out.query_provenance = out.plan.query_provenance;

    if (!out.plan.status.ok()) {
        out.status = status_from_kvrt(out.plan.status);
        return out;
    }
    if (!kvrt::verify_plan_receipt(out.plan)) {
        out.status = make_rejected("plan-receipt-invalid");
        return out;
    }
    if (!out.plan.budget_satisfied) {
        out.status = make_rejected("over-budget");
        return out;
    }
    if (config.max_plan_bytes > 0u &&
        out.plan.planned_bytes > config.max_plan_bytes) {
        out.status = make_rejected("over-budget");
        return out;
    }
    const uint64_t units =
            uint64_t(config.layers) * uint64_t(config.heads);
    if (out.plan.assignments.size() != units ||
        out.plan.layers != config.layers || out.plan.heads != config.heads) {
        out.status = make_rejected("plan-shape");
        return out;
    }
    if (!config.pinned_lossless.empty() &&
        out.plan.pinned_lossless_units != config.pinned_lossless.size()) {
        out.status = make_rejected("pinned-lossless-violated");
        return out;
    }
    for (const kvrt::RuntimeUnitAssignment & a : out.plan.assignments) {
        if (a.id.layer >= config.layers || a.id.head >= config.heads) {
            out.status = make_rejected("plan-unit-range");
            return out;
        }
        if (!codec_id_allowed_in(resolved.runtime_codec_ids, a.codec_id)) {
            out.status = make_rejected("plan-codec-not-allowed");
            return out;
        }
    }

    out.config_sha256 = resolved.sha256;
    out.plan_canonical_json = kvrt::plan_canonical_json(out.plan);
    out.plan_sha256 = kvrt::plan_sha256(out.plan);
    out.plan_receipt_sha256 = kvrt::plan_receipt_sha256(out.plan);

    std::string s = "{";
    s += "\"schema\":" + ju32(kSchemaVersion);
    s += ",\"kind\":\"server-kv-runtime-bridge-plan\"";
    s += ",\"config_sha256\":" + jstr(out.config_sha256);
    s += ",\"control\":" + jstr(control_mode_name(out.control));
    s += ",\"fixture_label\":" + jstr(out.fixture_label);
    s += ",\"data_provenance\":" + jstr(out.data_provenance);
    s += ",\"query_provenance\":" + jstr(out.query_provenance);
    s += ",\"plan_sha256\":" + jstr(out.plan_sha256);
    s += ",\"plan_receipt_sha256\":" + jstr(out.plan_receipt_sha256);
    s += ",\"layers\":" + ju32(out.plan.layers);
    s += ",\"heads\":" + ju32(out.plan.heads);
    s += ",\"units\":" + ju32(out.plan.units);
    s += ",\"planned_bytes\":" + ju64(out.plan.planned_bytes);
    s += ",\"budget_bytes\":" + ju64(out.plan.budget_bytes);
    s += ",\"budget_satisfied\":" + jbool(out.plan.budget_satisfied);
    s += ",\"symmetric_table\":" + jbool(out.plan.symmetric_table);
    s += ",\"informative\":" + jbool(out.plan.informative);
    s += "}";
    out.canonical_json = s;
    out.sha256 = sha256_hex(s);
    out.status = make_ok();
    return out;
}

bool verify_bridge_plan(const BridgePlan & plan, std::string * reason) {
    if (!plan.status.ok()) {
        if (reason != nullptr) *reason = plan.status.token();
        return false;
    }
    if (!kvrt::verify_plan_receipt(plan.plan)) {
        if (reason != nullptr) *reason = "RED:tamper";
        return false;
    }
    if (kvrt::plan_canonical_json(plan.plan) != plan.plan_canonical_json ||
        kvrt::plan_sha256(plan.plan) != plan.plan_sha256 ||
        kvrt::plan_receipt_sha256(plan.plan) != plan.plan_receipt_sha256) {
        if (reason != nullptr) *reason = "RED:tamper";
        return false;
    }
    const uint32_t units = plan.plan.layers * plan.plan.heads;
    if (plan.plan.units != units || plan.plan.assignments.size() != units ||
        !plan.plan.budget_satisfied) {
        if (reason != nullptr) *reason = "RED:tamper";
        return false;
    }
    std::string s = "{";
    s += "\"schema\":" + ju32(kSchemaVersion);
    s += ",\"kind\":\"server-kv-runtime-bridge-plan\"";
    s += ",\"config_sha256\":" + jstr(plan.config_sha256);
    s += ",\"control\":" + jstr(control_mode_name(plan.control));
    s += ",\"fixture_label\":" + jstr(plan.fixture_label);
    s += ",\"data_provenance\":" + jstr(plan.data_provenance);
    s += ",\"query_provenance\":" + jstr(plan.query_provenance);
    s += ",\"plan_sha256\":" + jstr(plan.plan_sha256);
    s += ",\"plan_receipt_sha256\":" + jstr(plan.plan_receipt_sha256);
    s += ",\"layers\":" + ju32(plan.plan.layers);
    s += ",\"heads\":" + ju32(plan.plan.heads);
    s += ",\"units\":" + ju32(plan.plan.units);
    s += ",\"planned_bytes\":" + ju64(plan.plan.planned_bytes);
    s += ",\"budget_bytes\":" + ju64(plan.plan.budget_bytes);
    s += ",\"budget_satisfied\":" + jbool(plan.plan.budget_satisfied);
    s += ",\"symmetric_table\":" + jbool(plan.plan.symmetric_table);
    s += ",\"informative\":" + jbool(plan.plan.informative);
    s += "}";
    if (s != plan.canonical_json || sha256_hex(s) != plan.sha256) {
        if (reason != nullptr) *reason = "RED:tamper";
        return false;
    }
    if (reason != nullptr) *reason = "OK";
    return true;
}

// -----------------------------------------------------------------------------
// ServerKvRuntimeBridge
// -----------------------------------------------------------------------------

struct ServerKvRuntimeBridge::Impl {
    BridgeRequest request;
    BridgeConfig config;
    ResolvedBridgeConfig resolved;
    BridgePlan plan;
    std::unique_ptr<kvrt::AttentionKvRuntime> runtime;
    kvrt::AccessContext access;
    std::vector<std::string> unit_codec;
    ControlMode control = ControlMode::Guarded;

    bool unmanaged() const noexcept { return control == ControlMode::Unmanaged; }

    Status gate_status() const {
        if (unmanaged()) return make_ok();
        if (!resolved.status.ok()) return resolved.status;
        if (!resolved.access_status.ok()) return resolved.access_status;
        if (resolved.quiet_token.rfind("NODATA:", 0) == 0) {
            return status_from_token(resolved.quiet_token);
        }
        return make_ok();
    }

    std::string codec_for(uint32_t layer, uint32_t head) const {
        if (layer >= config.layers || head >= config.heads) return std::string();
        const size_t idx = size_t(layer) * size_t(config.heads) + size_t(head);
        if (idx >= unit_codec.size()) return resolved.primary_runtime_codec;
        return unit_codec[idx];
    }

    Status latency_check(uint64_t before, uint64_t after) const {
        if (unmanaged()) return make_ok();
        if (config.latency_budget_ticks == 0u) return make_ok();
        const uint64_t delta = after >= before ? after - before : 0u;
        if (delta > config.latency_budget_ticks) {
            return make_rejected("latency-budget-exceeded");
        }
        return make_ok();
    }
};

ServerKvRuntimeBridge::ServerKvRuntimeBridge() : impl_(new Impl()) {}
ServerKvRuntimeBridge::~ServerKvRuntimeBridge() = default;

CreateResult ServerKvRuntimeBridge::create(const BridgeRequest & request,
                                           const BridgeConfig & config,
                                           ControlMode control) {
    CreateResult out;
    ResolvedBridgeConfig resolved = resolve_bridge_config(request, config, control);
    if (!resolved.status.ok()) {
        out.status = resolved.status;
        return out;
    }
    BridgePlan plan = build_bridge_plan(resolved, config);
    if (!plan.status.ok()) {
        out.status = plan.status;
        return out;
    }
    kvrt::CreateResult cr = kvrt::AttentionKvRuntime::create(
            resolved.runtime, config.layers, config.heads, config.tokens,
            config.dim);
    if (!cr.status.ok()) {
        out.status = status_from_kvrt(cr.status);
        return out;
    }

    std::unique_ptr<ServerKvRuntimeBridge> bridge(new ServerKvRuntimeBridge());
    Impl & im = *bridge->impl_;
    im.request = request;
    im.config = config;
    im.resolved = std::move(resolved);
    im.plan = std::move(plan);
    im.runtime = std::move(cr.runtime);
    im.access = make_access(request);
    im.control = control;

    const uint32_t units = config.layers * config.heads;
    im.unit_codec.assign(units, im.resolved.primary_runtime_codec);
    std::vector<std::string> plan_assign(units, std::string());
    for (uint32_t l = 0; l < config.layers; ++l) {
        for (uint32_t h = 0; h < config.heads; ++h) {
            plan_assign[size_t(l) * config.heads + h] =
                    plan_assignment_codec(im.plan.plan, l, h);
        }
    }

    auto allowed = [&](const std::string & id) {
        return !id.empty() &&
               codec_id_allowed_in(im.resolved.runtime_codec_ids, id);
    };

    if (control == ControlMode::Guarded) {
        for (uint32_t l = 0; l < config.layers; ++l) {
            for (uint32_t h = 0; h < config.heads; ++h) {
                const size_t idx = size_t(l) * config.heads + h;
                im.unit_codec[idx] = allowed(plan_assign[idx])
                        ? plan_assign[idx]
                        : im.resolved.primary_runtime_codec;
            }
        }
    } else if (control == ControlMode::ConfigOnly) {
        for (uint32_t i = 0; i < units; ++i) {
            im.unit_codec[i] = im.resolved.primary_runtime_codec;
        }
    } else if (control == ControlMode::Static) {
        std::vector<std::string> choice;
        if (!control_codecs(im.plan.plan, "static", choice) ||
            choice.size() != units) {
            if (!control_codecs(im.plan.plan, "uniform", choice) ||
                choice.size() != units) {
                choice = plan_assign;
            }
        }
        for (uint32_t i = 0; i < units; ++i) {
            im.unit_codec[i] = allowed(choice[i])
                    ? choice[i]
                    : im.resolved.primary_runtime_codec;
        }
    } else {
        // Unmanaged: same attention-aware plan assignment as Guarded; only
        // bridge admission gates are bypassed.
        for (uint32_t l = 0; l < config.layers; ++l) {
            for (uint32_t h = 0; h < config.heads; ++h) {
                const size_t idx = size_t(l) * config.heads + h;
                im.unit_codec[idx] = allowed(plan_assign[idx])
                        ? plan_assign[idx]
                        : im.resolved.primary_runtime_codec;
            }
        }
    }

    out.bridge = std::move(bridge);
    out.status = make_ok();
    return out;
}

const ResolvedBridgeConfig & ServerKvRuntimeBridge::resolved() const noexcept {
    return impl_->resolved;
}

const BridgePlan & ServerKvRuntimeBridge::bridge_plan() const noexcept {
    return impl_->plan;
}

const kvrt::RuntimeConfig & ServerKvRuntimeBridge::runtime_config() const noexcept {
    return impl_->resolved.runtime;
}

const horizon::KvCodecPolicyConfig &
ServerKvRuntimeBridge::policy_config() const noexcept {
    return impl_->resolved.policy;
}

ControlMode ServerKvRuntimeBridge::control() const noexcept {
    return impl_->control;
}

uint32_t ServerKvRuntimeBridge::layers() const noexcept { return impl_->config.layers; }
uint32_t ServerKvRuntimeBridge::heads() const noexcept { return impl_->config.heads; }
uint32_t ServerKvRuntimeBridge::tokens() const noexcept { return impl_->config.tokens; }
uint32_t ServerKvRuntimeBridge::dim() const noexcept { return impl_->config.dim; }
uint32_t ServerKvRuntimeBridge::pages_per_unit() const noexcept {
    return impl_->runtime ? impl_->runtime->pages_per_unit() : 0u;
}

const std::string & ServerKvRuntimeBridge::codec_for_unit(uint32_t layer,
                                                          uint32_t head) const {
    static const std::string empty;
    if (layer >= impl_->config.layers || head >= impl_->config.heads) {
        return empty;
    }
    const size_t idx = size_t(layer) * impl_->config.heads + head;
    return idx < impl_->unit_codec.size() ? impl_->unit_codec[idx] : empty;
}

Status ServerKvRuntimeBridge::access_gate() const {
    if (impl_->unmanaged()) return make_ok();
    return impl_->resolved.access_status;
}

Status ServerKvRuntimeBridge::quiet_gate() const {
    if (impl_->unmanaged()) return make_ok();
    if (impl_->resolved.quiet_token.rfind("NODATA:", 0) == 0) {
        return status_from_token(impl_->resolved.quiet_token);
    }
    return make_ok();
}

BridgeStoreResult ServerKvRuntimeBridge::store_page(
        uint32_t layer, uint32_t head, uint32_t page,
        const std::vector<float> & keys, const std::vector<float> & values,
        bool pin, bool attention_critical, bool replace) {
    BridgeStoreResult out;
    Impl & im = *impl_;
    const Status gate = im.gate_status();
    if (!gate.ok()) {
        out.status = gate;
        return out;
    }
    if (!im.runtime) {
        out.status = make_rejected("runtime-closed");
        return out;
    }
    const std::string codec = im.codec_for(layer, head);
    if (codec.empty()) {
        out.status = make_rejected("unknown-codec");
        return out;
    }
    const kvrt::PageKey key{layer, head, page};
    const uint64_t before = im.runtime->metrics().modeled_ticks;
    kvrt::StoreResult sr = im.runtime->store_page(
            im.access, key, keys, values, codec, pin, attention_critical,
            replace);
    const uint64_t after = im.runtime->metrics().modeled_ticks;
    out.runtime = std::move(sr);
    if (!out.runtime.status.ok()) {
        out.status = status_from_kvrt(out.runtime.status);
        return out;
    }
    const Status lat = im.latency_check(before, after);
    if (!lat.ok()) {
        out.status = lat;
        return out;
    }
    out.status = make_ok();
    return out;
}

BridgeGetResult ServerKvRuntimeBridge::get_page(uint32_t layer, uint32_t head,
                                                uint32_t page) {
    BridgeGetResult out;
    Impl & im = *impl_;
    const Status gate = im.gate_status();
    if (!gate.ok()) {
        out.status = gate;
        return out;
    }
    if (!im.runtime) {
        out.status = make_rejected("runtime-closed");
        return out;
    }
    const kvrt::PageKey key{layer, head, page};
    const uint64_t before = im.runtime->metrics().modeled_ticks;
    kvrt::GetResult gr = im.runtime->get_page(im.access, key);
    const uint64_t after = im.runtime->metrics().modeled_ticks;
    out.runtime = std::move(gr);
    if (!out.runtime.status.ok()) {
        out.status = status_from_kvrt(out.runtime.status);
        return out;
    }
    const Status lat = im.latency_check(before, after);
    if (!lat.ok()) {
        out.status = lat;
        return out;
    }
    out.status = make_ok();
    return out;
}

Status ServerKvRuntimeBridge::prefetch_page(uint32_t layer, uint32_t head,
                                            uint32_t page) {
    Impl & im = *impl_;
    const Status gate = im.gate_status();
    if (!gate.ok()) return gate;
    if (!im.runtime) return make_rejected("runtime-closed");
    const kvrt::PageKey key{layer, head, page};
    const uint64_t before = im.runtime->metrics().modeled_ticks;
    const kvrt::Status st = im.runtime->prefetch_page(im.access, key);
    const uint64_t after = im.runtime->metrics().modeled_ticks;
    if (!st.ok()) return status_from_kvrt(st);
    return im.latency_check(before, after);
}

Status ServerKvRuntimeBridge::prefetch_lookahead(uint32_t layer, uint32_t head,
                                                 uint32_t page, uint32_t count,
                                                 uint32_t * out_prefetched) {
    Impl & im = *impl_;
    const Status gate = im.gate_status();
    if (!gate.ok()) {
        if (out_prefetched != nullptr) *out_prefetched = 0u;
        return gate;
    }
    if (!im.runtime) return make_rejected("runtime-closed");
    const kvrt::PageKey key{layer, head, page};
    const uint64_t before = im.runtime->metrics().modeled_ticks;
    const kvrt::Status st = im.runtime->prefetch_lookahead(
            im.access, key, count, out_prefetched);
    const uint64_t after = im.runtime->metrics().modeled_ticks;
    if (!st.ok()) return status_from_kvrt(st);
    return im.latency_check(before, after);
}

Status ServerKvRuntimeBridge::pin_page(uint32_t layer, uint32_t head,
                                       uint32_t page) {
    Impl & im = *impl_;
    const Status gate = im.gate_status();
    if (!gate.ok()) return gate;
    if (!im.runtime) return make_rejected("runtime-closed");
    const kvrt::PageKey key{layer, head, page};
    const uint64_t before = im.runtime->metrics().modeled_ticks;
    const kvrt::Status st = im.runtime->pin_page(im.access, key);
    const uint64_t after = im.runtime->metrics().modeled_ticks;
    if (!st.ok()) return status_from_kvrt(st);
    return im.latency_check(before, after);
}

Status ServerKvRuntimeBridge::unpin_page(uint32_t layer, uint32_t head,
                                         uint32_t page) {
    Impl & im = *impl_;
    const Status gate = im.gate_status();
    if (!gate.ok()) return gate;
    if (!im.runtime) return make_rejected("runtime-closed");
    const kvrt::PageKey key{layer, head, page};
    const kvrt::Status st = im.runtime->unpin_page(im.access, key);
    return status_from_kvrt(st);
}

Status ServerKvRuntimeBridge::set_attention_critical(uint32_t layer,
                                                     uint32_t head,
                                                     uint32_t page,
                                                     bool critical) {
    Impl & im = *impl_;
    const Status gate = im.gate_status();
    if (!gate.ok()) return gate;
    if (!im.runtime) return make_rejected("runtime-closed");
    const kvrt::PageKey key{layer, head, page};
    const uint64_t before = im.runtime->metrics().modeled_ticks;
    const kvrt::Status st = im.runtime->set_attention_critical(
            im.access, key, critical);
    const uint64_t after = im.runtime->metrics().modeled_ticks;
    if (!st.ok()) return status_from_kvrt(st);
    return im.latency_check(before, after);
}

Status ServerKvRuntimeBridge::clear_hot() {
    Impl & im = *impl_;
    const Status gate = im.gate_status();
    if (!gate.ok()) return gate;
    if (!im.runtime) return make_rejected("runtime-closed");
    return status_from_kvrt(im.runtime->clear_hot());
}

Status ServerKvRuntimeBridge::page_info(uint32_t layer, uint32_t head,
                                        uint32_t page,
                                        kvrt::PageInfo & out) const {
    const Impl & im = *impl_;
    out = kvrt::PageInfo{};
    const Status gate = im.gate_status();
    if (!gate.ok()) return gate;
    if (!im.runtime) return make_rejected("runtime-closed");
    const kvrt::PageKey key{layer, head, page};
    return status_from_kvrt(im.runtime->page_info(im.access, key, out));
}

bool ServerKvRuntimeBridge::contains(uint32_t layer, uint32_t head,
                                     uint32_t page) const {
    const Impl & im = *impl_;
    if (!im.runtime) return false;
    const kvrt::PageKey key{layer, head, page};
    return im.runtime->contains(im.access, key);
}

const kvrt::RuntimeMetrics & ServerKvRuntimeBridge::metrics() const {
    return impl_->runtime->metrics();
}

std::string ServerKvRuntimeBridge::state_digest() const {
    return impl_->runtime ? impl_->runtime->state_digest() : std::string();
}

BridgeReceipt ServerKvRuntimeBridge::receipt() const {
    const Impl & im = *impl_;
    BridgeReceipt r;
    r.control = control_mode_name(im.control);
    r.config_sha256 = im.resolved.sha256;
    r.server_kv_sha256 = im.resolved.kv.sha256;
    r.policy_sha256 = im.resolved.policy_sha256;
    r.runtime_config_sha256 = im.resolved.runtime_config_sha256;
    r.plan_sha256 = im.plan.plan_sha256;
    r.plan_receipt_sha256 = im.plan.plan_receipt_sha256;
    r.cache_state_digest = state_digest();
    r.quiet_token = im.resolved.quiet_token;
    r.access_ok = im.resolved.access_status.ok();
    r.gates_enforced = im.resolved.gates_enforced;
    r.deletion_free = true;
    r.canonical_json = canonical_bridge_receipt_json(r);
    r.sha256 = sha256_hex(r.canonical_json);
    return r;
}

bool ServerKvRuntimeBridge::verify_receipt(const BridgeReceipt & receipt,
                                           std::string * reason) const {
    if (!verify_bridge_receipt(receipt, reason)) return false;
    const BridgeReceipt cur = this->receipt();
    if (cur.canonical_json != receipt.canonical_json ||
        cur.sha256 != receipt.sha256 ||
        cur.cache_state_digest != receipt.cache_state_digest) {
        if (reason != nullptr) *reason = "RED:tamper";
        return false;
    }
    if (reason != nullptr) *reason = "OK";
    return true;
}

bool ServerKvRuntimeBridge::debug_replace_envelope(
        uint32_t layer, uint32_t head, uint32_t page,
        std::vector<uint8_t> envelope, bool update_record_metadata) {
    Impl & im = *impl_;
    if (!im.runtime) return false;
    const kvrt::PageKey key{layer, head, page};
    return im.runtime->debug_replace_envelope(im.access, key,
                                              std::move(envelope),
                                              update_record_metadata);
}

const std::vector<uint8_t> * ServerKvRuntimeBridge::debug_envelope(
        uint32_t layer, uint32_t head, uint32_t page) const {
    const Impl & im = *impl_;
    if (!im.runtime) return nullptr;
    const kvrt::PageKey key{layer, head, page};
    return im.runtime->debug_envelope(im.access, key);
}

// -----------------------------------------------------------------------------
// Synthetic validation pass
// -----------------------------------------------------------------------------

SyntheticValidationReport run_synthetic_validation(const BridgeRequest & request,
                                                   const BridgeConfig & config,
                                                   ControlMode control) {
    SyntheticValidationReport report;
    report.control = control;
    report.layers = config.layers;
    report.heads = config.heads;
    report.tokens = config.tokens;
    report.dim = config.dim;
    report.units = uint64_t(config.layers) * uint64_t(config.heads);

    CreateResult cr = ServerKvRuntimeBridge::create(request, config, control);
    if (!cr.status.ok() || !cr.bridge) {
        report.status = cr.status.ok() ? make_rejected("bridge-create") : cr.status;
        return report;
    }
    ServerKvRuntimeBridge & bridge = *cr.bridge;
    report.fixture_label = bridge.bridge_plan().fixture_label;
    report.data_provenance = bridge.bridge_plan().data_provenance;
    report.query_provenance = bridge.bridge_plan().query_provenance;
    report.plan_sha256 = bridge.bridge_plan().plan_sha256;
    report.pages_per_unit = bridge.pages_per_unit();
    if (report.pages_per_unit == 0u) {
        report.status = make_rejected("page-shape");
        return report;
    }

    std::string why;
    if (!verify_bridge_plan(bridge.bridge_plan(), &why)) {
        report.status = status_from_token(why);
        return report;
    }
    report.plan_verified = true;
    report.lossless_exact = bridge.resolved().lossless;
    report.max_observed_rel_error = 0.0;

    const uint32_t pages = report.pages_per_unit;
    for (uint32_t l = 0; l < config.layers; ++l) {
        for (uint32_t h = 0; h < config.heads; ++h) {
            // Store all synthetic pages for this unit.
            for (uint32_t p = 0; p < pages; ++p) {
                const std::vector<float> keys =
                        make_page_block(l, h, p, config.tokens_per_page,
                                        config.dim, config.query_seed, 0.0f);
                const std::vector<float> values =
                        make_page_block(l, h, p, config.tokens_per_page,
                                        config.dim, config.query_seed ^ 0x5555u,
                                        1.0f);
                BridgeStoreResult sr = bridge.store_page(
                        l, h, p, keys, values, false, false, false);
                if (!sr.status.ok()) {
                    report.status = sr.status;
                    return report;
                }
                ++report.pages_stored;
                if (std::isfinite(sr.runtime.rel_error)) {
                    report.max_observed_rel_error =
                            std::max(report.max_observed_rel_error,
                                     sr.runtime.rel_error);
                }
            }
            // Retrieve (cold miss then hot hit), prefetch and pin.
            for (uint32_t p = 0; p < pages; ++p) {
                const std::vector<float> keys =
                        make_page_block(l, h, p, config.tokens_per_page,
                                        config.dim, config.query_seed, 0.0f);
                const std::vector<float> values =
                        make_page_block(l, h, p, config.tokens_per_page,
                                        config.dim, config.query_seed ^ 0x5555u,
                                        1.0f);
                if (p + 1u == pages && p > 0u) {
                    const Status pst = bridge.prefetch_page(l, h, p);
                    if (!pst.ok()) {
                        report.status = pst;
                        return report;
                    }
                }
                BridgeGetResult gr = bridge.get_page(l, h, p);
                if (!gr.status.ok()) {
                    report.status = gr.status;
                    return report;
                }
                ++report.pages_retrieved;
                if (gr.runtime.hit) ++report.hits;
                if (gr.runtime.miss) ++report.misses;
                std::vector<float> ref;
                ref.reserve(keys.size() + values.size());
                ref.insert(ref.end(), keys.begin(), keys.end());
                ref.insert(ref.end(), values.begin(), values.end());
                std::vector<float> got;
                got.reserve(gr.runtime.keys.size() + gr.runtime.values.size());
                got.insert(got.end(), gr.runtime.keys.begin(),
                           gr.runtime.keys.end());
                got.insert(got.end(), gr.runtime.values.begin(),
                           gr.runtime.values.end());
                const double rel = relative_frobenius(ref, got);
                if (!std::isfinite(rel)) {
                    report.status = make_rejected("non-finite-roundtrip");
                    return report;
                }
                report.max_observed_rel_error =
                        std::max(report.max_observed_rel_error, rel);
                if (bridge.resolved().lossless) {
                    if (!exact_equal_floats(ref, got)) report.lossless_exact = false;
                }
                if (!gr.runtime.hit) {
                    BridgeGetResult hit = bridge.get_page(l, h, p);
                    if (!hit.status.ok() || !hit.runtime.hit) {
                        report.status = hit.status.ok()
                                ? make_rejected("hot-hit-missing")
                                : hit.status;
                        return report;
                    }
                    ++report.pages_retrieved;
                    ++report.hits;
                    if (!exact_equal_floats(gr.runtime.keys, hit.runtime.keys) ||
                        !exact_equal_floats(gr.runtime.values,
                                            hit.runtime.values)) {
                        report.status = make_rejected("hot-hit-mismatch");
                        return report;
                    }
                }
            }
            // Pin the first page of every unit and verify page_info.
            const Status pin_st = bridge.pin_page(l, h, 0u);
            if (!pin_st.ok()) {
                report.status = pin_st;
                return report;
            }
            kvrt::PageInfo info;
            const Status pi_st = bridge.page_info(l, h, 0u, info);
            if (!pi_st.ok() || !info.pinned) {
                report.status = pi_st.ok() ? make_rejected("pin-not-observed")
                                           : pi_st;
                return report;
            }
            ++report.pinned_pages;

            // Prefetch metric delta (reported deterministically).
            const kvrt::RuntimeMetrics & m = bridge.metrics();
            report.prefetch_fills = m.prefetch_fills;
            report.modeled_ticks = m.modeled_ticks;
        }
    }

    report.cache_state_digest = bridge.state_digest();
    report.cache_state_digest_present = !report.cache_state_digest.empty();
    const BridgeReceipt receipt = bridge.receipt();
    if (!bridge.verify_receipt(receipt, &why)) {
        report.status = status_from_token(why);
        return report;
    }
    report.receipt_verified = true;
    report.receipt_sha256 = receipt.sha256;
    report.status = make_ok();
    return report;
}

} // namespace serverkvrt
} // namespace cyber_llama
