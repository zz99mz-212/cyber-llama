// R213 clean-room deterministic KV-codec showdown / Pareto driver.
//
// Classical scalar CPU only, C++17 standard library only. Every fixture is
// SYNTHETIC. See the header for the contract.

#include "cyber_llama/kv_codec_showdown.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <functional>
#include <map>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

// -----------------------------------------------------------------------------
// Optional codec headers. A header that is not visible at compile time makes
// its codec unavailable: the adapter is not built and the manifest reports
// NODATA:header-missing. Nothing is assumed about a header that is not there.
// -----------------------------------------------------------------------------

#if defined(__has_include)
#  if __has_include("cyber_llama/kv_quant_ladder.hpp")
#    define KVSHOWDOWN_HAVE_QUANT_LADDER 1
#  else
#    define KVSHOWDOWN_HAVE_QUANT_LADDER 0
#  endif
#  if __has_include("cyber_llama/kv_error_compensation.hpp")
#    define KVSHOWDOWN_HAVE_ERROR_COMPENSATION 1
#  else
#    define KVSHOWDOWN_HAVE_ERROR_COMPENSATION 0
#  endif
#  if __has_include("cyber_llama/kv_head_sharing.hpp")
#    define KVSHOWDOWN_HAVE_HEAD_SHARING 1
#  else
#    define KVSHOWDOWN_HAVE_HEAD_SHARING 0
#  endif
#  if __has_include("cyber_llama/spectral_tensor_kv.hpp")
#    define KVSHOWDOWN_HAVE_SPECTRAL_TENSOR 1
#  else
#    define KVSHOWDOWN_HAVE_SPECTRAL_TENSOR 0
#  endif
#  if __has_include("cyber_llama/shard_kv.hpp")
#    define KVSHOWDOWN_HAVE_SHARD_KV 1
#  else
#    define KVSHOWDOWN_HAVE_SHARD_KV 0
#  endif
#  if __has_include("cyber_llama/kv_dictionary_codec.hpp")
#    define KVSHOWDOWN_HAVE_DICTIONARY 1
#  else
#    define KVSHOWDOWN_HAVE_DICTIONARY 0
#  endif
#  if __has_include("cyber_llama/kv_outlier_codec.hpp")
#    define KVSHOWDOWN_HAVE_OUTLIER 1
#  else
#    define KVSHOWDOWN_HAVE_OUTLIER 0
#  endif
#else
#  define KVSHOWDOWN_HAVE_QUANT_LADDER 0
#  define KVSHOWDOWN_HAVE_ERROR_COMPENSATION 0
#  define KVSHOWDOWN_HAVE_HEAD_SHARING 0
#  define KVSHOWDOWN_HAVE_SPECTRAL_TENSOR 0
#  define KVSHOWDOWN_HAVE_SHARD_KV 0
#  define KVSHOWDOWN_HAVE_DICTIONARY 0
#  define KVSHOWDOWN_HAVE_OUTLIER 0
#endif

#if KVSHOWDOWN_HAVE_QUANT_LADDER
#include "cyber_llama/kv_quant_ladder.hpp"
#endif
#if KVSHOWDOWN_HAVE_ERROR_COMPENSATION
#include "cyber_llama/kv_error_compensation.hpp"
#endif
#if KVSHOWDOWN_HAVE_HEAD_SHARING
#include "cyber_llama/kv_head_sharing.hpp"
#endif
#if KVSHOWDOWN_HAVE_SPECTRAL_TENSOR
#include "cyber_llama/spectral_tensor_kv.hpp"
#endif
#if KVSHOWDOWN_HAVE_SHARD_KV
#include "cyber_llama/shard_kv.hpp"
#endif
#if KVSHOWDOWN_HAVE_DICTIONARY
#include "cyber_llama/kv_dictionary_codec.hpp"
#endif
#if KVSHOWDOWN_HAVE_OUTLIER
#include "cyber_llama/kv_outlier_codec.hpp"
#endif

namespace cyber_llama {
namespace kvshowdown {

const char * execution_class() noexcept { return "classical-cpu-deterministic"; }

const char * scope_note() noexcept {
    return "synthetic-kv-fixtures-only:not-live-model-quality";
}

const char * module_version() noexcept { return "R213-kvshowdown-1"; }

const char * availability_name(Availability availability) noexcept {
    switch (availability) {
        case Availability::Available:
            return "available";
        case Availability::HeaderMissing:
            return "header-missing";
        case Availability::SourceMissing:
            return "source-missing";
    }
    return "unknown";
}

namespace {

// -----------------------------------------------------------------------------
// Deterministic JSON helpers (classic C locale only)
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

std::string json_string(const std::string & s) {
    return "\"" + json_escape(s) + "\"";
}

std::string json_bool(bool b) { return b ? "true" : "false"; }

std::string fmt_double(double x) {
    if (!std::isfinite(x)) {
        return "null";
    }
    if (x == 0.0) {
        x = 0.0; // normalise negative zero
    }
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%.17g", x);
    return std::string(buf);
}

std::string string_array(const std::vector<std::string> & values) {
    std::string out = "[";
    for (size_t i = 0; i < values.size(); ++i) {
        if (i > 0) {
            out += ",";
        }
        out += json_string(values[i]);
    }
    out += "]";
    return out;
}

std::string dominance_array(const std::vector<kvqe::DominanceRelation> & rels) {
    std::string out = "[";
    for (size_t i = 0; i < rels.size(); ++i) {
        if (i > 0) {
            out += ",";
        }
        out += "[" + json_string(rels[i].dominator) + "," +
               json_string(rels[i].dominated) + "]";
    }
    out += "]";
    return out;
}

std::string ranking_array(const std::vector<kvqe::ParetoRankEntry> & ranking) {
    std::string out = "[";
    for (size_t i = 0; i < ranking.size(); ++i) {
        const kvqe::ParetoRankEntry & e = ranking[i];
        if (i > 0) {
            out += ",";
        }
        out += "{\"id\":" + json_string(e.id) +
               ",\"error_rank\":" + std::to_string(e.error_rank) +
               ",\"pareto_rank\":" + std::to_string(e.pareto_rank) +
               ",\"on_frontier\":" + json_bool(e.on_frontier) +
               ",\"dominated_by\":" + std::to_string(e.dominated_by) + "}";
    }
    out += "]";
    return out;
}

std::string points_array(const std::vector<kvqe::ParetoPoint> & points) {
    std::string out = "[";
    for (size_t i = 0; i < points.size(); ++i) {
        if (i > 0) {
            out += ",";
        }
        out += "{\"id\":" + json_string(points[i].id) +
               ",\"error\":" + fmt_double(points[i].error) +
               ",\"ratio\":" + fmt_double(points[i].ratio) + "}";
    }
    out += "]";
    return out;
}

bool file_exists(const std::string & path) {
    if (path.empty()) {
        return false;
    }
    std::ifstream in(path, std::ios::binary);
    return in.good();
}

[[maybe_unused]] bool is_power_of_two(uint32_t v) {
    return v != 0 && (v & (v - 1)) == 0;
}

// -----------------------------------------------------------------------------
// Status plumbing between the completed codecs and kvqe
// -----------------------------------------------------------------------------

// Codec status renderers return "OK", "NODATA:<reason>" or "RED:<reason>".
// Prefix the codec id after the typed marker so the origin stays visible.
[[maybe_unused]] kvqe::Status wrap_token(const std::string & codec_id,
                                       const char * token) {
    const std::string t = token == nullptr ? std::string("NODATA:unknown-status")
                                          : std::string(token);
    if (t == "OK") {
        return kvqe::make_ok();
    }
    if (t.compare(0, 4, "RED:") == 0) {
        return kvqe::make_rejected(codec_id + ":" + t.substr(4));
    }
    if (t.compare(0, 7, "NODATA:") == 0) {
        return kvqe::make_nodata(codec_id + ":" + t.substr(7));
    }
    return kvqe::make_nodata(codec_id + ":" + t);
}

[[maybe_unused]] kvqe::Status check_decoded(
        const std::string & codec_id, const kvqe::KvTensor & shape_ref,
        const std::vector<float> & out) {
    if (out.size() != shape_ref.elements()) {
        return kvqe::make_rejected(codec_id + ":shape-mismatch");
    }
    for (float v : out) {
        if (!std::isfinite(v)) {
            return kvqe::make_rejected(codec_id + ":nonfinite-output");
        }
    }
    return kvqe::make_ok();
}

// -----------------------------------------------------------------------------
// Adapter table
// -----------------------------------------------------------------------------

struct Adapter {
    std::string id;
    std::string family;
    std::string description;
    bool lossless_control = false;
    std::function<kvqe::Status(const kvqe::KvTensor &, std::vector<uint8_t> &)>
            encode;
    std::function<kvqe::Status(const std::vector<uint8_t> &,
                               const kvqe::KvTensor &, std::vector<float> &)>
            decode;
};

#if KVSHOWDOWN_HAVE_QUANT_LADDER
Adapter make_quant_ladder_adapter(const AdapterConfig & cfg, uint8_t bits) {
    Adapter a;
    a.id = "quant_ladder_" + std::to_string(bits);
    a.family = "quant-ladder";
    a.description = "KVQL rotated symmetric scalar quant, " +
                    std::to_string(bits) + "-bit";
    a.encode = [cfg, bits](const kvqe::KvTensor & keys,
                           std::vector<uint8_t> & wire) -> kvqe::Status {
        const kvqe::Status v = kvqe::validate_tensor(keys, "keys");
        if (!v.ok()) {
            return v;
        }
        kvquant::KvQuantConfig qcfg;
        qcfg.block_size = cfg.quant_block_size;
        qcfg.bits = bits;
        qcfg.mode = kvquant::KvQuantMode::Symmetric;
        qcfg.rotate = true;
        if (!kvquant::kv_quant_config_valid(qcfg)) {
            return kvqe::make_nodata("kv_quant_ladder:invalid-config");
        }
        kvquant::KvQuantStats stats;
        const kvquant::KvQuantStatus rc = kvquant::kv_quant_encode(
                keys.data.data(), keys.data.size(), qcfg, wire, &stats);
        if (rc != kvquant::KvQuantStatus::Ok) {
            return wrap_token("kv_quant_ladder",
                              kvquant::kv_quant_status_reason(rc));
        }
        return kvqe::make_ok();
    };
    a.decode = [](const std::vector<uint8_t> & wire,
                  const kvqe::KvTensor & shape_ref,
                  std::vector<float> & out) -> kvqe::Status {
        if (wire.empty()) {
            return kvqe::make_nodata("kv_quant_ladder:empty-wire");
        }
        kvquant::KvQuantStats stats;
        const kvquant::KvQuantStatus rc = kvquant::kv_quant_decode(
                wire.data(), wire.size(), out, &stats);
        if (rc != kvquant::KvQuantStatus::Ok) {
            return wrap_token("kv_quant_ladder",
                              kvquant::kv_quant_status_reason(rc));
        }
        return check_decoded("kv_quant_ladder", shape_ref, out);
    };
    return a;
}
#endif

#if KVSHOWDOWN_HAVE_ERROR_COMPENSATION
Adapter make_error_compensation_adapter(const AdapterConfig & cfg,
                                        uint8_t bits) {
    Adapter a;
    a.id = "error_comp_" + std::to_string(bits);
    a.family = "error-feedback";
    a.description = "KVEC error-feedback scalar quant, " +
                    std::to_string(bits) + "-bit";
    a.encode = [cfg, bits](const kvqe::KvTensor & keys,
                           std::vector<uint8_t> & wire) -> kvqe::Status {
        const kvqe::Status v = kvqe::validate_tensor(keys, "keys");
        if (!v.ok()) {
            return v;
        }
        kvec::KvEcConfig ecfg;
        ecfg.block_size = cfg.ec_block_size;
        ecfg.bits = bits;
        ecfg.gain = 1.0f;
        ecfg.decay = 1.0f;
        ecfg.dither = false;
        ecfg.lossless_raw = false;
        ecfg.auto_fallback = true;
        ecfg.integer_fast_path = true;
        if (!kvec::kv_ec_config_valid(ecfg)) {
            return kvqe::make_nodata("kv_error_compensation:invalid-config");
        }
        kvec::KvEcStats stats;
        const kvec::KvEcStatus rc = kvec::kv_ec_encode(
                keys.data.data(), keys.data.size(), ecfg, wire, &stats);
        if (rc != kvec::KvEcStatus::Ok) {
            return wrap_token("kv_error_compensation",
                              kvec::kv_ec_status_reason(rc));
        }
        return kvqe::make_ok();
    };
    a.decode = [](const std::vector<uint8_t> & wire,
                  const kvqe::KvTensor & shape_ref,
                  std::vector<float> & out) -> kvqe::Status {
        if (wire.empty()) {
            return kvqe::make_nodata("kv_error_compensation:empty-wire");
        }
        kvec::KvEcStats stats;
        const kvec::KvEcStatus rc = kvec::kv_ec_decode(
                wire.data(), wire.size(), out, &stats);
        if (rc != kvec::KvEcStatus::Ok) {
            return wrap_token("kv_error_compensation",
                              kvec::kv_ec_status_reason(rc));
        }
        return check_decoded("kv_error_compensation", shape_ref, out);
    };
    return a;
}
#endif

#if KVSHOWDOWN_HAVE_HEAD_SHARING
Adapter make_head_sharing_adapter(const AdapterConfig & cfg) {
    Adapter a;
    a.id = "head_sharing_r" + std::to_string(cfg.share_rank);
    a.family = "head-sharing";
    a.description = "KVSH shared-basis cross-head low-rank";
    a.encode = [cfg](const kvqe::KvTensor & keys,
                     std::vector<uint8_t> & wire) -> kvqe::Status {
        const kvqe::Status v = kvqe::validate_tensor(keys, "keys");
        if (!v.ok()) {
            return v;
        }
        const uint32_t max_possible = std::min(keys.tokens, keys.dim);
        uint32_t rank = std::min(cfg.share_rank, max_possible);
        rank = std::max(1u, rank);
        uint32_t max_rank = std::min(cfg.share_max_rank, max_possible);
        if (max_rank < rank) {
            max_rank = rank;
        }
        kvshare::KvHeadSharingConfig scfg;
        scfg.rank = rank;
        scfg.max_rank = max_rank;
        scfg.max_cluster_rel_error = cfg.share_cluster_rel_error;
        scfg.max_head_rel_error = cfg.share_head_rel_error;
        scfg.lossless_fallback = true;
        if (!kvshare::kv_share_config_valid(scfg)) {
            return kvqe::make_nodata("kv_head_sharing:invalid-config");
        }
        kvshare::KvShareStats stats;
        const int32_t rc = kvshare::kv_share_compress(
                keys.data.data(), keys.heads, keys.tokens, keys.dim, scfg,
                wire, &stats);
        if (rc != 0) {
            return wrap_token("kv_head_sharing",
                              kvshare::kv_share_status_reason(
                                      static_cast<kvshare::KvShareStatus>(rc)));
        }
        return kvqe::make_ok();
    };
    a.decode = [](const std::vector<uint8_t> & wire,
                  const kvqe::KvTensor & shape_ref,
                  std::vector<float> & out) -> kvqe::Status {
        if (wire.empty()) {
            return kvqe::make_nodata("kv_head_sharing:empty-wire");
        }
        uint32_t heads = 0;
        uint32_t tokens = 0;
        uint32_t dim = 0;
        kvshare::KvShareStats stats;
        const int32_t rc = kvshare::kv_share_decompress(
                wire.data(), wire.size(), out, &heads, &tokens, &dim, &stats);
        if (rc != 0) {
            return wrap_token("kv_head_sharing",
                              kvshare::kv_share_status_reason(
                                      static_cast<kvshare::KvShareStatus>(rc)));
        }
        if (heads != shape_ref.heads || tokens != shape_ref.tokens ||
            dim != shape_ref.dim) {
            return kvqe::make_rejected("kv_head_sharing:shape-mismatch");
        }
        return check_decoded("kv_head_sharing", shape_ref, out);
    };
    return a;
}
#endif

#if KVSHOWDOWN_HAVE_SPECTRAL_TENSOR
Adapter make_spectral_tensor_adapter(const AdapterConfig & cfg) {
    Adapter a;
    a.id = "spectral_tensor";
    a.family = "spectral-tensor";
    a.description = "ASTR spectral-tensor residual low-rank + quant";
    a.encode = [cfg](const kvqe::KvTensor & keys,
                     std::vector<uint8_t> & wire) -> kvqe::Status {
        const kvqe::Status v = kvqe::validate_tensor(keys, "keys");
        if (!v.ok()) {
            return v;
        }
        const uint32_t rows = keys.heads * keys.tokens;
        astr::AstrConfig acfg;
        acfg.max_rank = std::max(
                1u, std::min(cfg.astr_max_rank, std::min(rows, keys.dim)));
        acfg.enforce_error_budget = true;
        acfg.max_rel_error = 0.05;
        acfg.lossless_fallback = true;
        if (!astr::astr_config_valid(acfg)) {
            return kvqe::make_nodata("spectral_tensor_kv:invalid-config");
        }
        astr::AstrStats stats;
        const int32_t rc = astr::astr_kv_compress(
                keys.data.data(), rows, keys.dim, nullptr, acfg, wire, &stats);
        if (rc != 0) {
            return wrap_token("spectral_tensor_kv", astr::astr_status_reason(rc));
        }
        return kvqe::make_ok();
    };
    a.decode = [](const std::vector<uint8_t> & wire,
                  const kvqe::KvTensor & shape_ref,
                  std::vector<float> & out) -> kvqe::Status {
        if (wire.empty()) {
            return kvqe::make_nodata("spectral_tensor_kv:empty-wire");
        }
        uint32_t tokens = 0;
        uint32_t dim = 0;
        astr::AstrStats stats;
        const int32_t rc = astr::astr_kv_decompress(
                wire.data(), wire.size(), out, &tokens, &dim, &stats);
        if (rc != 0) {
            return wrap_token("spectral_tensor_kv", astr::astr_status_reason(rc));
        }
        if (tokens != shape_ref.heads * shape_ref.tokens ||
            dim != shape_ref.dim) {
            return kvqe::make_rejected("spectral_tensor_kv:shape-mismatch");
        }
        return check_decoded("spectral_tensor_kv", shape_ref, out);
    };
    return a;
}
#endif

#if KVSHOWDOWN_HAVE_SHARD_KV
Adapter make_shard_kv_adapter(const AdapterConfig & cfg) {
    Adapter a;
    a.id = "shard_kv";
    a.family = "shard-kv";
    a.description = "SHARD-KV spectral-Hadamard residual decomposition";
    a.encode = [cfg](const kvqe::KvTensor & keys,
                     std::vector<uint8_t> & wire) -> kvqe::Status {
        const kvqe::Status v = kvqe::validate_tensor(keys, "keys");
        if (!v.ok()) {
            return v;
        }
        const uint32_t rows = keys.heads * keys.tokens;
        shardkv::ShardKvConfig scfg;
        scfg.max_rank = std::max(
                1u, std::min(cfg.shard_max_rank, std::min(rows, keys.dim)));
        scfg.rotate = is_power_of_two(keys.dim);
        if (!shardkv::shard_kv_config_valid(scfg)) {
            return kvqe::make_nodata("shard_kv:invalid-config");
        }
        shardkv::ShardKvStats stats;
        const shardkv::ShardKvStatus rc = shardkv::shard_kv_encode(
                keys.data.data(), rows, keys.dim, nullptr, scfg, wire, &stats);
        if (rc != shardkv::ShardKvStatus::Ok) {
            return wrap_token("shard_kv", shardkv::shard_kv_status_reason(rc));
        }
        return kvqe::make_ok();
    };
    a.decode = [](const std::vector<uint8_t> & wire,
                  const kvqe::KvTensor & shape_ref,
                  std::vector<float> & out) -> kvqe::Status {
        if (wire.empty()) {
            return kvqe::make_nodata("shard_kv:empty-wire");
        }
        uint32_t tokens = 0;
        uint32_t dim = 0;
        shardkv::ShardKvStats stats;
        const shardkv::ShardKvStatus rc = shardkv::shard_kv_decode(
                wire.data(), wire.size(), out, &tokens, &dim, &stats);
        if (rc != shardkv::ShardKvStatus::Ok) {
            return wrap_token("shard_kv", shardkv::shard_kv_status_reason(rc));
        }
        if (tokens != shape_ref.heads * shape_ref.tokens ||
            dim != shape_ref.dim) {
            return kvqe::make_rejected("shard_kv:shape-mismatch");
        }
        return check_decoded("shard_kv", shape_ref, out);
    };
    return a;
}
#endif

#if KVSHOWDOWN_HAVE_DICTIONARY
Adapter make_dictionary_adapter(const AdapterConfig & cfg) {
    Adapter a;
    a.id = "dictionary";
    a.family = "dictionary";
    a.description = "KVDC learned dictionary + sparse residual (self-trained)";
    a.encode = [cfg](const kvqe::KvTensor & keys,
                     std::vector<uint8_t> & wire) -> kvqe::Status {
        const kvqe::Status v = kvqe::validate_tensor(keys, "keys");
        if (!v.ok()) {
            return v;
        }
        const size_t rows = static_cast<size_t>(keys.heads) * keys.tokens;
        if (keys.dim > kvdict::kKvDictMaxDim) {
            return kvqe::make_nodata("kv_dictionary_codec:dim-too-large");
        }
        const size_t train_rows =
                std::min<size_t>(rows, cfg.dict_max_train_blocks);
        kvdict::KvDictTrainConfig tcfg;
        tcfg.max_atoms = std::max(1u, cfg.dict_max_atoms);
        tcfg.svd_atoms = std::min(2u, tcfg.max_atoms);
        tcfg.kmeans_atoms = std::min(4u, tcfg.max_atoms - tcfg.svd_atoms);
        tcfg.max_iterations = 4;
        tcfg.refine_iterations = 1;
        tcfg.max_sparse_atoms = std::min(4u, tcfg.max_atoms);
        tcfg.max_train_blocks = static_cast<uint32_t>(train_rows);
        tcfg.seed = 1;
        if (!kvdict::kv_dict_train_config_valid(tcfg)) {
            return kvqe::make_nodata("kv_dictionary_codec:invalid-train-config");
        }
        kvdict::KvDictDictionary dict;
        kvdict::KvDictTrainStats train_stats;
        const kvdict::KvDictStatus trc = kvdict::kv_dict_train_dictionary(
                keys.data.data(), train_rows, keys.dim, tcfg, dict,
                &train_stats);
        if (trc != kvdict::KvDictStatus::Ok) {
            return wrap_token("kv_dictionary_codec",
                              kvdict::kv_dict_status_reason(trc));
        }
        kvdict::KvDictCodecConfig ccfg;
        ccfg.max_sparse_atoms =
                std::min(cfg.dict_max_sparse_atoms, dict.num_atoms);
        ccfg.coefficient_bits = 8;
        ccfg.min_residual_bits = 2;
        ccfg.max_residual_bits = 4;
        ccfg.max_rel_error = cfg.dict_max_rel_error;
        ccfg.lossless_fallback = true;
        if (!kvdict::kv_dict_config_valid(ccfg)) {
            return kvqe::make_nodata("kv_dictionary_codec:invalid-config");
        }
        kvdict::KvDictStats stats;
        const kvdict::KvDictStatus rc = kvdict::kv_dict_encode(
                dict, keys.data.data(), rows, ccfg, wire, &stats);
        if (rc != kvdict::KvDictStatus::Ok) {
            return wrap_token("kv_dictionary_codec",
                              kvdict::kv_dict_status_reason(rc));
        }
        return kvqe::make_ok();
    };
    a.decode = [](const std::vector<uint8_t> & wire,
                  const kvqe::KvTensor & shape_ref,
                  std::vector<float> & out) -> kvqe::Status {
        if (wire.empty()) {
            return kvqe::make_nodata("kv_dictionary_codec:empty-wire");
        }
        kvdict::KvDictStats stats;
        const kvdict::KvDictStatus rc = kvdict::kv_dict_decode(
                wire.data(), wire.size(), out, &stats);
        if (rc != kvdict::KvDictStatus::Ok) {
            return wrap_token("kv_dictionary_codec",
                              kvdict::kv_dict_status_reason(rc));
        }
        return check_decoded("kv_dictionary_codec", shape_ref, out);
    };
    return a;
}
#endif

#if KVSHOWDOWN_HAVE_OUTLIER
Adapter make_outlier_adapter(const AdapterConfig & cfg) {
    Adapter a;
    a.id = "outlier";
    a.family = "outlier";
    // Coordinate selection: the channel-selection lane of this codec does not
    // round-trip in this checkout, so it is not exercised or claimed here.
    a.description = "KVOC outlier split + rotated dense quant (coordinate mode)";
    a.encode = [cfg](const kvqe::KvTensor & keys,
                     std::vector<uint8_t> & wire) -> kvqe::Status {
        const kvqe::Status v = kvqe::validate_tensor(keys, "keys");
        if (!v.ok()) {
            return v;
        }
        const uint32_t rows = keys.heads * keys.tokens;
        kvoutlier::KvOutlierConfig ocfg;
        ocfg.block_size = cfg.outlier_block_size;
        ocfg.outlier_k = cfg.outlier_k;
        ocfg.select_mode = kvoutlier::KvOutlierSelectMode::Coordinate;
        ocfg.outlier_precision = kvoutlier::KvOutlierPrecision::F16;
        ocfg.base_bits = 4;
        ocfg.min_bits = 2;
        ocfg.max_bits = 8;
        ocfg.rotate = is_power_of_two(cfg.outlier_block_size);
        ocfg.adaptive_bits = true;
        ocfg.target_rel_error = cfg.outlier_target_rel_error;
        ocfg.exact_fallback = true;
        if (!kvoutlier::kv_outlier_config_valid(ocfg, keys.dim)) {
            return kvqe::make_nodata("kv_outlier_codec:invalid-config");
        }
        kvoutlier::KvOutlierStats stats;
        const kvoutlier::KvOutlierStatus rc =
                kvoutlier::kv_outlier_encode_block(
                        keys.data.data(), rows, keys.dim, ocfg, wire, &stats);
        if (rc != kvoutlier::KvOutlierStatus::Ok) {
            return wrap_token("kv_outlier_codec",
                              kvoutlier::kv_outlier_status_reason(rc));
        }
        return kvqe::make_ok();
    };
    a.decode = [](const std::vector<uint8_t> & wire,
                  const kvqe::KvTensor & shape_ref,
                  std::vector<float> & out) -> kvqe::Status {
        if (wire.empty()) {
            return kvqe::make_nodata("kv_outlier_codec:empty-wire");
        }
        size_t rows = 0;
        size_t width = 0;
        kvoutlier::KvOutlierStats stats;
        const kvoutlier::KvOutlierStatus rc =
                kvoutlier::kv_outlier_decode_block(
                        wire.data(), wire.size(), out, rows, width, &stats);
        if (rc != kvoutlier::KvOutlierStatus::Ok) {
            return wrap_token("kv_outlier_codec",
                              kvoutlier::kv_outlier_status_reason(rc));
        }
        if (rows != shape_ref.heads * shape_ref.tokens ||
            width != shape_ref.dim) {
            return kvqe::make_rejected("kv_outlier_codec:shape-mismatch");
        }
        return check_decoded("kv_outlier_codec", shape_ref, out);
    };
    return a;
}
#endif

std::vector<Adapter> build_adapters(const AdapterConfig & cfg) {
    (void)cfg; // unused when every optional codec header is absent
    std::vector<Adapter> adapters;
#if KVSHOWDOWN_HAVE_QUANT_LADDER
    adapters.push_back(make_quant_ladder_adapter(cfg, 8));
    adapters.push_back(make_quant_ladder_adapter(cfg, 4));
    adapters.push_back(make_quant_ladder_adapter(cfg, 2));
#endif
#if KVSHOWDOWN_HAVE_ERROR_COMPENSATION
    adapters.push_back(make_error_compensation_adapter(cfg, 8));
    adapters.push_back(make_error_compensation_adapter(cfg, 4));
#endif
#if KVSHOWDOWN_HAVE_HEAD_SHARING
    adapters.push_back(make_head_sharing_adapter(cfg));
#endif
#if KVSHOWDOWN_HAVE_SPECTRAL_TENSOR
    adapters.push_back(make_spectral_tensor_adapter(cfg));
#endif
#if KVSHOWDOWN_HAVE_SHARD_KV
    adapters.push_back(make_shard_kv_adapter(cfg));
#endif
#if KVSHOWDOWN_HAVE_DICTIONARY
    adapters.push_back(make_dictionary_adapter(cfg));
#endif
#if KVSHOWDOWN_HAVE_OUTLIER
    adapters.push_back(make_outlier_adapter(cfg));
#endif
    return adapters;
}

const Adapter * find_adapter(const std::vector<Adapter> & adapters,
                             const std::string & id) {
    for (const Adapter & a : adapters) {
        if (a.id == id) {
            return &a;
        }
    }
    return nullptr;
}

// Maps an adapter id to the optional codec module that provides it.
std::string adapter_module(const std::string & adapter_id) {
    if (adapter_id.compare(0, 13, "quant_ladder_") == 0) {
        return "kv_quant_ladder";
    }
    if (adapter_id.compare(0, 10, "error_comp") == 0) {
        return "kv_error_compensation";
    }
    if (adapter_id.compare(0, 12, "head_sharing") == 0) {
        return "kv_head_sharing";
    }
    if (adapter_id == "spectral_tensor") {
        return "spectral_tensor_kv";
    }
    if (adapter_id == "shard_kv") {
        return "shard_kv";
    }
    if (adapter_id == "dictionary") {
        return "kv_dictionary_codec";
    }
    if (adapter_id == "outlier") {
        return "kv_outlier_codec";
    }
    return "";
}

const kvqe::CodecEvalRow * find_row(const kvqe::EvalReport & report,
                                   const std::string & id) {
    for (const kvqe::CodecEvalRow & row : report.rows) {
        if (row.codec_id == id) {
            return &row;
        }
    }
    return nullptr;
}

const kvqe::ParetoRankEntry * find_rank(const kvqe::ParetoAnalysis & analysis,
                                       const std::string & id) {
    for (const kvqe::ParetoRankEntry & e : analysis.ranking) {
        if (e.id == id) {
            return &e;
        }
    }
    return nullptr;
}

// -----------------------------------------------------------------------------
// Matched-control audit
// -----------------------------------------------------------------------------

std::vector<ControlCheck> make_control_checks(const kvqe::EvalReport & report,
                                              uint64_t elements) {
    struct Spec {
        const char * id;
        const char * role;
        double expected_ratio;
    };
    const double n = static_cast<double>(elements);
    const double int8_bytes = n + 4.0;
    const double int4_bytes = std::floor((n + 1.0) / 2.0) + 4.0;
    const Spec specs[4] = {
        {"none", "lossless-control", 1.0},
        {"fp16", "matched-fp16", 2.0},
        {"naive_int8", "matched-int8", n > 0.0 ? 4.0 * n / int8_bytes : 0.0},
        {"naive_int4", "matched-naive-int4",
         n > 0.0 ? 4.0 * n / int4_bytes : 0.0},
    };
    std::vector<ControlCheck> checks;
    for (const Spec & spec : specs) {
        ControlCheck c;
        c.id = spec.id;
        c.role = spec.role;
        c.expected_ratio = spec.expected_ratio;
        const kvqe::CodecEvalRow * row = find_row(report, spec.id);
        if (row != nullptr) {
            c.present = true;
            c.status_ok = row->status.ok();
            c.status_token = row->status.token();
            if (c.status_ok) {
                c.relative_frobenius =
                        row->metrics.tensor.relative_frobenius;
                c.compression_ratio = row->metrics.compression_ratio;
                const double tol = std::max(
                        1.0e-9, std::fabs(c.expected_ratio) * 1.0e-6);
                c.expected_ratio_ok =
                        std::fabs(c.compression_ratio - c.expected_ratio) <=
                        tol;
            }
        }
        checks.push_back(c);
    }
    auto rel_of = [&checks](const char * id) -> double {
        for (const ControlCheck & c : checks) {
            if (c.id == id && c.status_ok) {
                return c.relative_frobenius;
            }
        }
        return -1.0;
    };
    for (ControlCheck & c : checks) {
        if (!c.status_ok) {
            c.expected_ordering_ok = false;
        } else if (c.id == "none") {
            c.expected_ordering_ok = c.relative_frobenius <= 1.0e-12;
        } else if (c.id == "fp16") {
            const double int8 = rel_of("naive_int8");
            c.expected_ordering_ok =
                    int8 < 0.0 || c.relative_frobenius <= int8 + 1.0e-15;
        } else if (c.id == "naive_int8") {
            const double int4 = rel_of("naive_int4");
            c.expected_ordering_ok =
                    int4 < 0.0 || c.relative_frobenius <= int4 + 1.0e-15;
        } else {
            c.expected_ordering_ok = true;
        }
    }
    return checks;
}

// -----------------------------------------------------------------------------
// Canonical summary JSON
// -----------------------------------------------------------------------------

std::string case_json(const CaseSummary & c) {
    std::ostringstream os;
    os << "{\"case_id\":" << json_string(c.case_id)
       << ",\"pattern\":" << json_string(c.pattern)
       << ",\"fixture_label\":" << json_string(c.fixture_label)
       << ",\"status\":" << json_string(c.status.token())
       << ",\"keys_sha256\":" << json_string(c.keys_sha256)
       << ",\"queries_sha256\":" << json_string(c.queries_sha256)
       << ",\"control_id\":" << json_string(c.control_id)
       << ",\"control_defined\":" << json_bool(c.control_defined)
       << ",\"control_matched\":" << json_bool(c.control_matched)
       << ",\"eval_receipt_sha256\":" << json_string(c.eval_receipt_sha256)
       << ",\"controls\":[";
    for (size_t i = 0; i < c.controls.size(); ++i) {
        const ControlCheck & cc = c.controls[i];
        if (i > 0) {
            os << ",";
        }
        os << "{\"id\":" << json_string(cc.id)
           << ",\"role\":" << json_string(cc.role)
           << ",\"present\":" << json_bool(cc.present)
           << ",\"status\":" << json_string(cc.status_token)
           << ",\"relative_frobenius\":" << fmt_double(cc.relative_frobenius)
           << ",\"compression_ratio\":" << fmt_double(cc.compression_ratio)
           << ",\"expected_ratio\":" << fmt_double(cc.expected_ratio)
           << ",\"expected_ratio_ok\":" << json_bool(cc.expected_ratio_ok)
           << ",\"expected_ordering_ok\":"
           << json_bool(cc.expected_ordering_ok) << "}";
    }
    os << "],\"rows\":[";
    for (size_t i = 0; i < c.rows.size(); ++i) {
        const kvqe::CodecEvalRow & row = c.rows[i];
        const kvqe::ParetoRankEntry * rank = find_rank(c.pareto, row.codec_id);
        if (i > 0) {
            os << ",";
        }
        os << "{\"codec_id\":" << json_string(row.codec_id)
           << ",\"family\":" << json_string(row.family)
           << ",\"synthetic_baseline\":" << json_bool(row.synthetic_baseline)
           << ",\"is_control\":" << json_bool(row.is_control)
           << ",\"status\":" << json_string(row.status.token())
           << ",\"metrics_sha256\":" << json_string(row.metrics_sha256)
           << ",\"metrics\":" << kvqe::metrics_canonical_json(row.metrics)
           << ",\"pareto_rank\":"
           << (rank == nullptr ? 0u : rank->pareto_rank)
           << ",\"on_frontier\":"
           << json_bool(rank != nullptr && rank->on_frontier)
           << ",\"dominated_by\":"
           << (rank == nullptr ? 0u : rank->dominated_by) << "}";
    }
    os << "],\"frontier\":" << string_array(c.pareto.frontier_ids)
       << ",\"dominance\":" << dominance_array(c.pareto.dominance)
       << ",\"ranking\":" << ranking_array(c.pareto.ranking) << "}";
    return os.str();
}

} // namespace

// -----------------------------------------------------------------------------
// Availability manifest
// -----------------------------------------------------------------------------

std::vector<CodecSource> codec_sources(const std::string & repo_root) {
    std::vector<CodecSource> out;
    auto add = [&out, &repo_root](const char * id, const char * family,
                                 const char * header, const char * source,
                                 bool compiled_in) {
        CodecSource s;
        s.id = id;
        s.family = family;
        s.header = header;
        s.source = source;
        if (!compiled_in) {
            s.availability = Availability::HeaderMissing;
            s.status_token = "NODATA:header-missing";
        } else if (!repo_root.empty() &&
                   !file_exists(repo_root + "/" + source)) {
            s.availability = Availability::SourceMissing;
            s.status_token = "NODATA:source-missing";
        } else {
            s.availability = Availability::Available;
            s.status_token = "OBSERVED";
        }
        out.push_back(std::move(s));
    };
    add("kv_dictionary_codec", "dictionary",
        "cyber_llama/kv_dictionary_codec.hpp",
        "src/cyber/kv_dictionary_codec.cpp",
        KVSHOWDOWN_HAVE_DICTIONARY != 0);
    add("kv_error_compensation", "error-feedback",
        "cyber_llama/kv_error_compensation.hpp",
        "src/cyber/kv_error_compensation.cpp",
        KVSHOWDOWN_HAVE_ERROR_COMPENSATION != 0);
    add("kv_head_sharing", "head-sharing",
        "cyber_llama/kv_head_sharing.hpp", "src/cyber/kv_head_sharing.cpp",
        KVSHOWDOWN_HAVE_HEAD_SHARING != 0);
    add("kv_outlier_codec", "outlier",
        "cyber_llama/kv_outlier_codec.hpp", "src/cyber/kv_outlier_codec.cpp",
        KVSHOWDOWN_HAVE_OUTLIER != 0);
    add("kv_quant_ladder", "quant-ladder",
        "cyber_llama/kv_quant_ladder.hpp", "src/cyber/kv_quant_ladder.cpp",
        KVSHOWDOWN_HAVE_QUANT_LADDER != 0);
    add("shard_kv", "shard-kv", "cyber_llama/shard_kv.hpp",
        "src/cyber/shard_kv.cpp", KVSHOWDOWN_HAVE_SHARD_KV != 0);
    add("spectral_tensor_kv", "spectral-tensor",
        "cyber_llama/spectral_tensor_kv.hpp",
        "src/cyber/spectral_tensor_kv.cpp",
        KVSHOWDOWN_HAVE_SPECTRAL_TENSOR != 0);
    std::sort(out.begin(), out.end(),
              [](const CodecSource & a, const CodecSource & b) {
                  return a.id < b.id;
              });
    return out;
}

// -----------------------------------------------------------------------------
// Wire-level adapter API
// -----------------------------------------------------------------------------

CodecWire encode_codec_wire(const std::string & codec_id,
                            const kvqe::KvTensor & keys,
                            const AdapterConfig & config) {
    CodecWire result;
    result.codec_id = codec_id;
    const std::vector<Adapter> adapters = build_adapters(config);
    const Adapter * adapter = find_adapter(adapters, codec_id);
    if (adapter == nullptr) {
        result.status = kvqe::make_nodata("codec-not-found:" + codec_id);
        return result;
    }
    result.status = adapter->encode(keys, result.wire);
    if (!result.status.ok()) {
        result.wire.clear();
    }
    return result;
}

kvqe::Status decode_codec_wire(const std::string & codec_id,
                               const std::vector<uint8_t> & wire,
                               const kvqe::KvTensor & shape_ref,
                               kvqe::KvTensor & out,
                               const AdapterConfig & config) {
    out = kvqe::KvTensor{};
    const std::vector<Adapter> adapters = build_adapters(config);
    const Adapter * adapter = find_adapter(adapters, codec_id);
    if (adapter == nullptr) {
        return kvqe::make_nodata("codec-not-found:" + codec_id);
    }
    std::vector<float> values;
    const kvqe::Status status = adapter->decode(wire, shape_ref, values);
    if (!status.ok()) {
        return status;
    }
    out = shape_ref;
    out.data = std::move(values);
    return kvqe::make_ok();
}

// -----------------------------------------------------------------------------
// Registry
// -----------------------------------------------------------------------------

kvqe::CodecRegistry make_showdown_registry(
        const std::string & repo_root,
        std::vector<CodecSource> * sources_out,
        const AdapterConfig & config) {
    kvqe::CodecRegistry registry = kvqe::make_baseline_registry();
    std::vector<CodecSource> sources = codec_sources(repo_root);
    std::map<std::string, bool> available;
    for (const CodecSource & s : sources) {
        available[s.id] = s.availability == Availability::Available;
    }
    const std::vector<Adapter> adapters = build_adapters(config);
    for (const Adapter & a : adapters) {
        const std::string module = adapter_module(a.id);
        const auto it = available.find(module);
        if (it == available.end() || !it->second) {
            continue;
        }
        kvqe::CodecEntry entry;
        entry.id = a.id;
        entry.family = a.family;
        entry.description = a.description;
        entry.synthetic_baseline = true;
        entry.lossless_control = a.lossless_control;
        entry.callback = [a](const kvqe::KvTensor & keys) {
            kvqe::CodecResult res;
            std::vector<uint8_t> wire;
            res.status = a.encode(keys, wire);
            if (!res.status.ok()) {
                return res;
            }
            std::vector<float> values;
            res.status = a.decode(wire, keys, values);
            if (!res.status.ok()) {
                return res;
            }
            res.reconstruction = keys;
            res.reconstruction.data = std::move(values);
            res.encoded_bytes = static_cast<uint64_t>(wire.size());
            return res;
        };
        (void)registry.add(entry);
    }
    if (sources_out != nullptr) {
        *sources_out = std::move(sources);
    }
    return registry;
}

// -----------------------------------------------------------------------------
// Showdown driver
// -----------------------------------------------------------------------------

ShowdownConfig default_showdown_config() {
    ShowdownConfig config;
    const kvqe::KvPattern patterns[4] = {
        kvqe::KvPattern::Clustered,
        kvqe::KvPattern::Outlier,
        kvqe::KvPattern::LowRank,
        kvqe::KvPattern::NeedleInHaystack,
    };
    for (kvqe::KvPattern pattern : patterns) {
        ShowdownCase c;
        c.id = kvqe::pattern_name(pattern);
        c.spec.pattern = pattern;
        config.cases.push_back(c);
    }
    return config;
}

ShowdownSummary run_showdown(const ShowdownConfig & config) {
    ShowdownSummary summary;
    summary.module_version = module_version();
    summary.execution_class = execution_class();
    summary.scope = scope_note();

    std::vector<CodecSource> sources;
    const kvqe::CodecRegistry registry =
            make_showdown_registry(config.repo_root, &sources,
                                   config.adapters);
    summary.availability = std::move(sources);
    for (const kvqe::CodecEntry & e : registry.entries()) {
        summary.registered_codecs.push_back(e.id);
    }
    std::sort(summary.registered_codecs.begin(),
              summary.registered_codecs.end());

    std::map<std::string, std::pair<double, double>> aggregate;
    std::map<std::string, uint32_t> aggregate_count;

    for (const ShowdownCase & c : config.cases) {
        CaseSummary cs;
        cs.case_id = c.id;
        cs.pattern = kvqe::pattern_name(c.spec.pattern);
        const kvqe::FixtureResult fixture =
                kvqe::make_synthetic_fixture(c.spec);
        if (!fixture.status.ok()) {
            cs.status = fixture.status;
            summary.cases.push_back(std::move(cs));
            continue;
        }
        kvqe::EvalRequest request;
        request.keys = fixture.fixture.keys;
        request.queries = fixture.fixture.queries;
        request.needles = fixture.fixture.needles;
        request.fixture_label = "SYNTHETIC:" + cs.pattern;
        request.codec_ids = config.codec_ids;
        request.config = config.eval;
        const kvqe::EvalReport report =
                kvqe::evaluate_kv_compression(request, registry);

        cs.fixture_label = report.fixture_label;
        cs.status = report.status;
        cs.keys_sha256 = report.keys_sha256;
        cs.queries_sha256 = report.queries_sha256;
        cs.control_id = report.control_id;
        cs.control_defined = report.control_defined;
        cs.control_matched = report.control_matched;
        cs.rows = report.rows;
        cs.pareto = report.pareto;
        cs.eval_receipt_sha256 = report.receipt_sha256;
        cs.controls = make_control_checks(report, request.keys.elements());

        for (const kvqe::CodecEvalRow & row : report.rows) {
            if (!row.status.ok()) {
                continue;
            }
            auto & sums = aggregate[row.codec_id];
            sums.first += row.metrics.tensor.relative_frobenius;
            sums.second += row.metrics.compression_ratio;
            ++aggregate_count[row.codec_id];
        }
        summary.cases.push_back(std::move(cs));
    }

    for (const auto & kv : aggregate) {
        const uint32_t count = aggregate_count[kv.first];
        if (count == 0) {
            continue;
        }
        kvqe::ParetoPoint p;
        p.id = kv.first;
        p.error = kv.second.first / static_cast<double>(count);
        p.ratio = kv.second.second / static_cast<double>(count);
        summary.aggregate_points.push_back(p);
    }
    summary.aggregate_pareto = kvqe::analyze_pareto(summary.aggregate_points);

    summary.receipt_sha256 = kvqe::sha256_hex(summary_payload_json(summary));
    summary.summary_json = summary_canonical_json(summary);
    return summary;
}

std::string summary_payload_json(const ShowdownSummary & summary) {
    std::ostringstream os;
    os << "{\"schema\":\"kvshowdown-receipt-v1\""
       << ",\"module\":\"kv_codec_showdown\""
       << ",\"module_version\":" << json_string(summary.module_version)
       << ",\"execution_class\":" << json_string(summary.execution_class)
       << ",\"scope\":" << json_string(summary.scope)
       << ",\"fixture_class\":" << json_string(summary.fixture_class)
       << ",\"synthetic\":" << json_bool(summary.synthetic)
       << ",\"availability\":[";
    for (size_t i = 0; i < summary.availability.size(); ++i) {
        const CodecSource & s = summary.availability[i];
        if (i > 0) {
            os << ",";
        }
        os << "{\"id\":" << json_string(s.id)
           << ",\"family\":" << json_string(s.family)
           << ",\"header\":" << json_string(s.header)
           << ",\"source\":" << json_string(s.source)
           << ",\"availability\":" << json_string(availability_name(s.availability))
           << ",\"status\":" << json_string(s.status_token) << "}";
    }
    os << "],\"registered_codecs\":" << string_array(summary.registered_codecs)
       << ",\"cases\":[";
    for (size_t i = 0; i < summary.cases.size(); ++i) {
        if (i > 0) {
            os << ",";
        }
        os << case_json(summary.cases[i]);
    }
    os << "],\"aggregate\":{\"points\":" << points_array(summary.aggregate_points)
       << ",\"frontier\":" << string_array(summary.aggregate_pareto.frontier_ids)
       << ",\"dominance\":"
       << dominance_array(summary.aggregate_pareto.dominance)
       << ",\"ranking\":" << ranking_array(summary.aggregate_pareto.ranking)
       << "}}";
    return os.str();
}

std::string summary_canonical_json(const ShowdownSummary & summary) {
    const std::string payload = summary_payload_json(summary);
    if (payload.empty() || payload.back() != '}') {
        return payload;
    }
    return payload.substr(0, payload.size() - 1) +
           ",\"receipt_sha256\":" + json_string(summary.receipt_sha256) + "}";
}

bool verify_summary_seal(const ShowdownSummary & summary) {
    if (summary.receipt_sha256.empty()) {
        return false;
    }
    if (kvqe::sha256_hex(summary_payload_json(summary)) !=
        summary.receipt_sha256) {
        return false;
    }
    if (!summary.summary_json.empty() &&
        summary.summary_json != summary_canonical_json(summary)) {
        return false;
    }
    return true;
}

std::string summary_line(const ShowdownSummary & summary) {
    std::ostringstream os;
    os << "kvshowdown " << summary.module_version
       << " class=" << summary.execution_class
       << " fixture=" << summary.fixture_class
       << " cases=" << summary.cases.size()
       << " codecs=" << summary.registered_codecs.size()
       << " frontier=";
    for (size_t i = 0; i < summary.aggregate_pareto.frontier_ids.size(); ++i) {
        if (i > 0) {
            os << ",";
        }
        os << summary.aggregate_pareto.frontier_ids[i];
    }
    os << " receipt=" << summary.receipt_sha256;
    return os.str();
}

} // namespace kvshowdown
} // namespace cyber_llama
