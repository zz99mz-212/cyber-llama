#include "cyber_llama/model_catalog.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <locale>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace cyber_llama {
namespace catalog {

// ---------------------------------------------------------------------------
// Small utilities
// ---------------------------------------------------------------------------

namespace {

bool ascii_space(char c) {
    return c == ' ' || c == '\t' || c == '\r' || c == '\n' || c == '\f' || c == '\v';
}

std::string trim_ascii(const std::string & s) {
    size_t b = 0;
    size_t e = s.size();
    while (b < e && ascii_space(s[b])) {
        ++b;
    }
    while (e > b && ascii_space(s[e - 1])) {
        --e;
    }
    return s.substr(b, e - b);
}

std::string upper_ascii(const std::string & s) {
    std::string out;
    out.reserve(s.size());
    for (char ch : s) {
        const unsigned char u = static_cast<unsigned char>(ch);
        out.push_back(static_cast<char>(std::toupper(u)));
    }
    return out;
}

std::string normalize_swa_pattern(const std::string & pattern, bool * ok) {
    std::string out;
    out.reserve(pattern.size());
    bool valid = true;
    for (char ch : pattern) {
        if (ch == 'T' || ch == 't' || ch == '1') {
            out.push_back('T');
        } else if (ch == 'F' || ch == 'f' || ch == '0') {
            out.push_back('F');
        } else if (ascii_space(ch)) {
            continue;
        } else {
            valid = false;
            break;
        }
    }
    if (ok) {
        *ok = valid;
    }
    return out;
}

bool is_hex64(const std::string & s) {
    if (s.size() != 64u) {
        return false;
    }
    for (char ch : s) {
        const bool digit = (ch >= '0' && ch <= '9');
        const bool lower = (ch >= 'a' && ch <= 'f');
        const bool upper = (ch >= 'A' && ch <= 'F');
        if (!(digit || lower || upper)) {
            return false;
        }
    }
    return true;
}

std::string json_escape(const std::string & s) {
    std::string out;
    out.reserve(s.size() + 8u);
    out.push_back('"');
    for (unsigned char c : s) {
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b";  break;
            case '\f': out += "\\f";  break;
            case '\n': out += "\\n";  break;
            case '\r': out += "\\r";  break;
            case '\t': out += "\\t";  break;
            default:
                if (c < 0x20u) {
                    static const char * hex = "0123456789abcdef";
                    out += "\\u00";
                    out.push_back(hex[(c >> 4u) & 0x0fu]);
                    out.push_back(hex[c & 0x0fu]);
                } else {
                    out.push_back(static_cast<char>(c));
                }
                break;
        }
    }
    out.push_back('"');
    return out;
}

std::string json_bool(bool v) {
    return v ? "true" : "false";
}

std::string json_double(double v) {
    if (!std::isfinite(v)) {
        return "null";
    }
    if (v == 0.0) {
        return "0";
    }
    std::ostringstream oss;
    oss.imbue(std::locale::classic());
    oss << std::setprecision(12) << std::defaultfloat << v;
    return oss.str();
}

std::string json_u32(uint32_t v) {
    return std::to_string(v);
}

std::string json_u64(uint64_t v) {
    return std::to_string(v);
}

std::string json_i32(int32_t v) {
    return std::to_string(v);
}

std::string json_obs_string(const std::string & s) {
    return s.empty() ? json_escape("NODATA:not-observed") : json_escape(s);
}

CatalogStatus fail_with(CatalogStatus st, const std::string & detail, std::string * reason) {
    if (reason) {
        *reason = "NODATA:" + detail;
    }
    return st;
}

struct QuantEntry {
    int32_t file_type;
    const char * name;
};

const QuantEntry kQuantEntries[] = {
    {1,  "F16"},
    {2,  "Q4_0"},
    {3,  "Q4_1"},
    {7,  "Q8_0"},
    {8,  "Q5_0"},
    {9,  "Q5_1"},
    {10, "Q2_K"},
    {11, "Q3_K_S"},
    {12, "Q3_K_M"},
    {13, "Q3_K_L"},
    {14, "Q4_K_S"},
    {15, "Q4_K_M"},
    {16, "Q5_K_S"},
    {17, "Q5_K_M"},
    {18, "Q6_K"},
    {19, "IQ2_XXS"},
    {20, "IQ2_XS"},
    {21, "Q2_K_S"},
    {22, "IQ3_XS"},
    {23, "IQ3_XXS"},
    {24, "IQ1_S"},
    {25, "IQ4_NL"},
    {26, "IQ3_S"},
    {27, "IQ3_M"},
    {28, "IQ2_S"},
    {29, "IQ2_M"},
    {30, "IQ4_XS"},
    {31, "IQ1_M"},
    {32, "BF16"},
    {36, "TQ1_0"},
    {37, "TQ2_0"},
    {38, "MXFP4_MOE"},
    {39, "NVFP4"},
    {40, "Q1_0"},
};

const char * quantization_upper_table_lookup(int32_t file_type) {
    for (const auto & e : kQuantEntries) {
        if (e.file_type == file_type) {
            return e.name;
        }
    }
    return nullptr;
}

CatalogStatus resolve_meta_quantization(
        const RawMetadata & meta,
        std::string * out_quant,
        int32_t * out_file_type,
        bool * out_present,
        std::string * reason) {
    std::string q;
    int32_t ft = -1;
    bool present = false;
    if (meta.quantization.has_value()) {
        const std::string trimmed = trim_ascii(*meta.quantization);
        if (!trimmed.empty()) {
            q = upper_ascii(trimmed);
            if (!quantization_tag_supported(q)) {
                return fail_with(
                        CatalogStatus::UnsupportedQuantization,
                        "unsupported-quantization:" + trimmed,
                        reason);
            }
            present = true;
        }
    }
    if (meta.file_type.has_value()) {
        const int32_t ft_in = *meta.file_type;
        const char * name = quantization_name_from_file_type(ft_in);
        if (name == nullptr) {
            return fail_with(
                    CatalogStatus::UnsupportedQuantization,
                    "unsupported-file-type:" + std::to_string(ft_in),
                    reason);
        }
        const std::string name_upper = upper_ascii(name);
        if (!q.empty() && q != name_upper) {
            return fail_with(
                    CatalogStatus::MetadataConflict,
                    "metadata-mismatch:quantization",
                    reason);
        }
        q = name_upper;
        ft = ft_in;
        present = true;
    } else if (!q.empty()) {
        ft = file_type_from_quantization(q);
    }
    if (out_quant) {
        *out_quant = q;
    }
    if (out_file_type) {
        *out_file_type = ft;
    }
    if (out_present) {
        *out_present = present;
    }
    return CatalogStatus::Ok;
}

CatalogStatus validate_meta_common(const RawMetadata & meta, std::string * reason) {
    if (meta.n_head.has_value()) {
        if (*meta.n_head == 0u) {
            return fail_with(CatalogStatus::MalformedDescriptor, "invalid-n-head", reason);
        }
    }
    if (meta.n_head_kv.has_value() && meta.n_head.has_value()) {
        if (*meta.n_head_kv > *meta.n_head) {
            return fail_with(CatalogStatus::MalformedDescriptor, "n-head-kv-exceeds-heads", reason);
        }
    }
    if (!meta.n_head_kv_per_layer.empty()) {
        if (meta.n_layer.has_value() && meta.n_head_kv_per_layer.size() != *meta.n_layer) {
            return fail_with(CatalogStatus::MalformedDescriptor, "n-head-kv-per-layer-size", reason);
        }
        uint32_t mx = 0;
        for (uint32_t v : meta.n_head_kv_per_layer) {
            if (meta.n_head.has_value() && v > *meta.n_head) {
                return fail_with(CatalogStatus::MalformedDescriptor, "n-head-kv-exceeds-heads", reason);
            }
            if (v > mx) {
                mx = v;
            }
        }
        if (meta.n_head_kv.has_value() && *meta.n_head_kv != mx) {
            return fail_with(CatalogStatus::MalformedDescriptor, "n-head-kv-layer-mismatch", reason);
        }
    }
    if (meta.swa_pattern.has_value() && !meta.swa_pattern->empty()) {
        bool ok = false;
        const std::string norm = normalize_swa_pattern(*meta.swa_pattern, &ok);
        if (!ok) {
            return fail_with(CatalogStatus::MalformedDescriptor, "invalid-swa-pattern", reason);
        }
        if (meta.n_layer.has_value() && norm.size() != *meta.n_layer) {
            return fail_with(CatalogStatus::MalformedDescriptor, "swa-pattern-size", reason);
        }
    }
    if (meta.shared_kv_layers.has_value() && meta.n_layer.has_value()) {
        if (*meta.shared_kv_layers > *meta.n_layer) {
            return fail_with(CatalogStatus::MalformedDescriptor, "shared-kv-layers-out-of-range", reason);
        }
    }
    if (meta.full_attention_interval.has_value() && *meta.full_attention_interval == 0u) {
        return fail_with(CatalogStatus::MalformedDescriptor, "invalid-full-attention-interval", reason);
    }
    if (meta.rope_freq_base.has_value()) {
        if (!std::isfinite(*meta.rope_freq_base) || *meta.rope_freq_base < 0.0) {
            return fail_with(CatalogStatus::MalformedDescriptor, "invalid-rope-freq-base", reason);
        }
    }
    if (meta.final_logit_softcap.has_value()) {
        if (!std::isfinite(*meta.final_logit_softcap) || *meta.final_logit_softcap < 0.0) {
            return fail_with(CatalogStatus::MalformedDescriptor, "invalid-final-logit-softcap", reason);
        }
    }
    if (meta.expert_used_count.has_value()) {
        if (!meta.expert_count.has_value()) {
            return fail_with(CatalogStatus::MalformedDescriptor, "expert-used-without-count", reason);
        }
        if (*meta.expert_used_count > *meta.expert_count) {
            return fail_with(CatalogStatus::MalformedDescriptor, "expert-used-exceeds-count", reason);
        }
    }
    if (meta.sha256.has_value() && !is_hex64(*meta.sha256)) {
        return fail_with(CatalogStatus::MalformedDescriptor, "invalid-sha256", reason);
    }
    return CatalogStatus::Ok;
}

bool u32_matches(const std::optional<uint32_t> & opt, uint32_t expected) {
    return !opt.has_value() || *opt == expected;
}

bool double_matches(const std::optional<double> & opt, double expected) {
    if (!opt.has_value()) {
        return true;
    }
    const double diff = *opt - expected;
    const double scale = std::max(1.0, std::fabs(expected));
    return std::fabs(diff) <= 1e-9 * scale;
}

std::vector<uint32_t> build_per_layer_kv(
        uint32_t n_layer,
        std::initializer_list<uint32_t> nonzero_layers,
        uint32_t kv_heads) {
    std::vector<uint32_t> v(n_layer, 0u);
    for (uint32_t il : nonzero_layers) {
        if (il < n_layer) {
            v[il] = kv_heads;
        }
    }
    return v;
}

std::string repeat_pattern(const char * unit, uint32_t count) {
    std::string out;
    for (uint32_t i = 0; i < count; ++i) {
        out += unit;
    }
    return out;
}

void apply_default_loop_profile(ModelDescriptor & d) {
    d.loop_capable = d.n_layer >= 4u;
    if (d.loop_capable) {
        d.max_loops = 8u;
        d.supports_heun_rk2 = true;
        d.supports_norm_match = true;
        d.final_pass_state_commit = true;
        d.loopable_ranges.clear();
        d.loopable_ranges.push_back(default_core_window(d.n_layer));
        d.loop_kv_sharing = KvSharing::Shared;
        d.hop_supported = true;
        d.hop_min_window_layers = 1u;
        d.hop_max_window_layers = d.n_layer;
        d.hop_shared_kv_allowed = true;
        d.hop_gated_kv_allowed = true;
        d.hop_max_kv_ratio = 1.25;
    }
}

ModelDescriptor make_lfm2_descriptor() {
    ModelDescriptor d;
    d.arch = "lfm2";
    d.model_id = "LFM2.5-1.2B-Instruct-Q8_0";
    d.model_name = "LiquidAI_LFM2.5 1.2B Instruct";
    d.size_label = "1.2B";
    d.quantization = "Q8_0";
    d.file_type = 7;
    d.n_layer = 16;
    d.n_embd = 2048;
    d.n_head = 32;
    d.n_head_kv = 8;
    d.head_dim_k = 64;
    d.head_dim_v = 64;
    d.n_ctx = 128000;
    d.n_vocab = 65536;
    d.n_head_kv_per_layer = build_per_layer_kv(16u, {2u, 5u, 8u, 10u, 12u, 14u}, 8u);
    d.rope_type = "neox";
    d.rope_freq_base = 1000000.0;
    d.rope_dim = 64;
    d.rope_scaling = "none";
    d.swa_window = 0;
    d.n_kv_layers = 6;
    d.n_attention_layers = 6;
    d.n_recurrent_layers = 10;
    d.full_attention_interval = 0;
    d.recurrent_kind = RecurrentKind::ShortConv;
    d.is_moe = false;
    d.shortconv_l_cache = 3;
    d.layer_kv_reuse = false;
    apply_default_loop_profile(d);
    d.source_path = "/home/mike/.lmstudio/models/lmstudio-community/LFM2.5-1.2B-Instruct-GGUF/LFM2.5-1.2B-Instruct-Q8_0.gguf";
    d.file_size_bytes = 1246255456ULL;
    d.sha256 = "c40c8a9239dbc2d8874c5508110b9b1f3d325376eecffdba7bce2dcb49a0207c";
    return d;
}

ModelDescriptor make_nemotron_h_descriptor() {
    ModelDescriptor d;
    d.arch = "nemotron_h";
    d.model_id = "NVIDIA-Nemotron-3-Nano-4B-Q8_0";
    d.model_name = "Lmstudio Community_Nn";
    d.size_label = "4.0B";
    d.quantization = "Q8_0";
    d.file_type = 7;
    d.n_layer = 42;
    d.n_embd = 3136;
    d.n_head = 40;
    d.n_head_kv = 8;
    d.head_dim_k = 128;
    d.head_dim_v = 128;
    d.n_ctx = 1048576;
    d.n_vocab = 131072;
    d.n_head_kv_per_layer = build_per_layer_kv(42u, {12u, 17u, 24u, 32u}, 8u);
    d.rope_type = "none";
    d.rope_freq_base = 0.0;
    d.rope_dim = 78;
    d.rope_scaling = "none";
    d.swa_window = 0;
    d.n_kv_layers = 4;
    d.n_attention_layers = 4;
    d.n_recurrent_layers = 21;
    d.full_attention_interval = 0;
    d.recurrent_kind = RecurrentKind::Mamba2;
    d.is_moe = false;
    d.ssm_conv_kernel = 4;
    d.ssm_group_count = 8;
    d.ssm_inner_size = 7680;
    d.ssm_state_size = 128;
    d.ssm_dt_rank = 96;
    d.layer_kv_reuse = false;
    apply_default_loop_profile(d);
    d.source_path = "/home/mike/.lmstudio/models/lmstudio-community/NVIDIA-Nemotron-3-Nano-4B-GGUF/NVIDIA-Nemotron-3-Nano-4B-Q8_0.gguf";
    d.file_size_bytes = 4233677952ULL;
    d.sha256 = "f872b1bec0aed30659d0b4c7ba312905a3f23f3cd9ca22696185dcf5db8000e1";
    return d;
}

ModelDescriptor make_gemma3_descriptor() {
    ModelDescriptor d;
    d.arch = "gemma3";
    d.model_id = "rnj-1-instruct-Q4_K_M";
    d.model_name = "EssentialAI_rnj 1 Instruct";
    d.size_label = "8.3B";
    d.quantization = "Q4_K_M";
    d.file_type = 15;
    d.n_layer = 32;
    d.n_embd = 4096;
    d.n_head = 32;
    d.n_head_kv = 8;
    d.head_dim_k = 128;
    d.head_dim_v = 128;
    d.n_ctx = 32768;
    d.n_vocab = 128256;
    d.rope_type = "neox";
    d.rope_freq_base = 10000.0;
    d.rope_dim = 128;
    d.rope_scaling = "yarn:factor=4,orig_ctx=8192,beta_fast=64,beta_slow=1,ext=1";
    d.final_logit_softcap = 30.0;
    d.swa_window = 0;
    d.n_kv_layers = 32;
    d.n_attention_layers = 32;
    d.n_recurrent_layers = 0;
    d.full_attention_interval = 0;
    d.recurrent_kind = RecurrentKind::None;
    d.is_moe = false;
    d.layer_kv_reuse = false;
    apply_default_loop_profile(d);
    d.source_path = "/home/mike/.lmstudio/models/lmstudio-community/rnj-1-instruct-GGUF/rnj-1-instruct-Q4_K_M.gguf";
    d.file_size_bytes = 5113914368ULL;
    d.sha256 = "20db36d08f35e2fd83a8214787c22e9a7e74765c6d3fee65698a5e60d870ad26";
    return d;
}

ModelDescriptor make_gemma4_descriptor() {
    ModelDescriptor d;
    d.arch = "gemma4";
    d.model_id = "gemma-4-E4B-it-Q4_K_M";
    d.model_name = "Gemma 4 E4B";
    d.size_label = "7.5B";
    d.quantization = "Q4_K_M";
    d.file_type = 15;
    d.n_layer = 42;
    d.n_embd = 2560;
    d.n_head = 8;
    d.n_head_kv = 2;
    d.head_dim_k = 512;
    d.head_dim_v = 512;
    d.head_dim_k_swa = 256;
    d.head_dim_v_swa = 256;
    d.n_ctx = 131072;
    d.n_vocab = 262144;
    d.rope_type = "neox";
    d.rope_freq_base = 1000000.0;
    d.rope_dim = 512;
    d.rope_scaling = "swa:freq_base_swa=10000,dim_swa=256;full_layers:rope_freqs";
    d.final_logit_softcap = 30.0;
    d.n_embd_per_layer = 256;
    d.swa_window = 512;
    d.swa_pattern = repeat_pattern("TTTTTF", 7u);
    d.shared_kv_layers = 18;
    d.n_kv_layers = 24;
    d.n_attention_layers = 42;
    d.n_recurrent_layers = 0;
    d.full_attention_interval = 0;
    d.recurrent_kind = RecurrentKind::None;
    d.is_moe = false;
    d.layer_kv_reuse = true;
    apply_default_loop_profile(d);
    d.source_path = "/home/mike/.lmstudio/models/lmstudio-community/gemma-4-E4B-it-GGUF/gemma-4-E4B-it-Q4_K_M.gguf";
    d.file_size_bytes = 5335291936ULL;
    d.sha256 = "0ffb122c8b6921f13cbc34186e052524d0b5803b17f4867b7197a561400b3770";
    return d;
}

ModelDescriptor make_qwen35_descriptor() {
    ModelDescriptor d;
    d.arch = "qwen35";
    d.model_id = "Qwen3.5-9B-Q4_K_M";
    d.model_name = "Qwen_Qwen3.5 9B";
    d.size_label = "9B";
    d.quantization = "Q4_K_M";
    d.file_type = 15;
    d.n_layer = 32;
    d.n_embd = 4096;
    d.n_head = 16;
    d.n_head_kv = 4;
    d.head_dim_k = 256;
    d.head_dim_v = 256;
    d.n_ctx = 262144;
    d.n_vocab = 248320;
    d.rope_type = "imrope";
    d.rope_freq_base = 10000000.0;
    d.rope_dim = 64;
    d.rope_scaling = "mrope_sections:11,11,10,0";
    d.swa_window = 0;
    d.n_kv_layers = 8;
    d.n_attention_layers = 8;
    d.n_recurrent_layers = 24;
    d.full_attention_interval = 4;
    d.recurrent_kind = RecurrentKind::GatedDeltaNet;
    d.is_moe = false;
    d.ssm_conv_kernel = 4;
    d.ssm_group_count = 16;
    d.ssm_inner_size = 4096;
    d.ssm_state_size = 128;
    d.ssm_dt_rank = 32;
    d.layer_kv_reuse = false;
    apply_default_loop_profile(d);
    d.source_path = "/home/mike/.lmstudio/models/lmstudio-community/Qwen3.5-9B-GGUF/Qwen3.5-9B-Q4_K_M.gguf";
    d.file_size_bytes = 5627044256ULL;
    d.sha256 = "cd76ec205963b3b33350093e6904d9de16c4e666fd104e1f632d25c7f15f2a13";
    return d;
}

const char * v_lfm2_aliases[] = {
    "lfm2.5", "lfm2.5-1.2b", "lfm2-1.2b", "lfm2_5",
    "lfm2.5-1.2b-instruct-q8_0",
};
const char * v_nemotron_aliases[] = {
    "nemotron-h", "nemotron-3-nano-4b", "nemotron_3_nano_4b",
    "nemotron3-nano-4b",
};
const char * v_gemma3_aliases[] = {
    "gemma-3", "rnj-1", "rnj1", "rnj-1-instruct", "essentialai-rnj-1",
};
const char * v_gemma4_aliases[] = {
    "gemma-4", "gemma4-e4b", "gemma-4-e4b", "gemma-4-e4b-it-q4_k_m",
};
const char * v_qwen35_aliases[] = {
    "qwen3.5", "qwen3.5-9b", "qwen35-9b", "qwen3_5",
    "qwen3.5-9b-q4_k_m",
};

std::vector<std::string> to_vec(const char * const * p, size_t n) {
    std::vector<std::string> out;
    out.reserve(n);
    for (size_t i = 0; i < n; ++i) {
        out.emplace_back(p[i]);
    }
    return out;
}

ModelCatalog make_builtin_catalog() {
    ModelCatalog c;
    std::string reason;

    (void) c.add_model(make_lfm2_descriptor(),
            to_vec(v_lfm2_aliases, sizeof(v_lfm2_aliases) / sizeof(v_lfm2_aliases[0])),
            &reason);
    (void) c.add_model(make_nemotron_h_descriptor(),
            to_vec(v_nemotron_aliases, sizeof(v_nemotron_aliases) / sizeof(v_nemotron_aliases[0])),
            &reason);
    (void) c.add_model(make_gemma3_descriptor(),
            to_vec(v_gemma3_aliases, sizeof(v_gemma3_aliases) / sizeof(v_gemma3_aliases[0])),
            &reason);
    (void) c.add_model(make_gemma4_descriptor(),
            to_vec(v_gemma4_aliases, sizeof(v_gemma4_aliases) / sizeof(v_gemma4_aliases[0])),
            &reason);
    (void) c.add_model(make_qwen35_descriptor(),
            to_vec(v_qwen35_aliases, sizeof(v_qwen35_aliases) / sizeof(v_qwen35_aliases[0])),
            &reason);
    return c;
}

} // namespace

// ---------------------------------------------------------------------------
// Public utilities
// ---------------------------------------------------------------------------

const char * catalog_status_name(CatalogStatus status) noexcept {
    switch (status) {
        case CatalogStatus::Ok:                      return "ok";
        case CatalogStatus::InvalidArgument:         return "invalid-argument";
        case CatalogStatus::MalformedDescriptor:     return "malformed-descriptor";
        case CatalogStatus::InsufficientMetadata:    return "insufficient-metadata";
        case CatalogStatus::UnsupportedQuantization: return "unsupported-quantization";
        case CatalogStatus::UnknownArchitecture:     return "unknown-architecture";
        case CatalogStatus::UnsupportedLoop:         return "unsupported-loop";
        case CatalogStatus::UnsupportedHop:          return "unsupported-hop";
        case CatalogStatus::DuplicateRegistration:   return "duplicate-registration";
        case CatalogStatus::MetadataConflict:        return "metadata-conflict";
    }
    return "unknown-status";
}

const char * catalog_status_reason(CatalogStatus status) noexcept {
    switch (status) {
        case CatalogStatus::Ok:                      return "OK";
        case CatalogStatus::InvalidArgument:         return "NODATA:invalid-argument";
        case CatalogStatus::MalformedDescriptor:     return "NODATA:malformed-descriptor";
        case CatalogStatus::InsufficientMetadata:    return "NODATA:insufficient-metadata";
        case CatalogStatus::UnsupportedQuantization: return "NODATA:unsupported-quantization";
        case CatalogStatus::UnknownArchitecture:     return "NODATA:unknown-architecture";
        case CatalogStatus::UnsupportedLoop:         return "NODATA:loop-unsupported-arch";
        case CatalogStatus::UnsupportedHop:          return "NODATA:hop-unsupported-arch";
        case CatalogStatus::DuplicateRegistration:   return "NODATA:duplicate-registration";
        case CatalogStatus::MetadataConflict:        return "NODATA:metadata-conflict";
    }
    return "NODATA:unknown-status";
}

const char * quantization_name_from_file_type(int32_t file_type) noexcept {
    return quantization_upper_table_lookup(file_type);
}

int32_t file_type_from_quantization(const std::string & quantization) noexcept {
    const std::string tag = upper_ascii(trim_ascii(quantization));
    for (const auto & e : kQuantEntries) {
        if (tag == e.name) {
            return e.file_type;
        }
    }
    return -1;
}

bool quantization_tag_supported(const std::string & quantization) noexcept {
    const std::string tag = upper_ascii(trim_ascii(quantization));
    if (tag == "F32") {
        return true;
    }
    return file_type_from_quantization(tag) >= 0;
}

std::string normalize_arch_token(const std::string & token) {
    const std::string trimmed = trim_ascii(token);
    std::string out;
    out.reserve(trimmed.size());
    for (char ch : trimmed) {
        const unsigned char u = static_cast<unsigned char>(ch);
        out.push_back(static_cast<char>(std::tolower(u)));
    }
    return out;
}

const char * recurrent_kind_name(RecurrentKind kind) noexcept {
    switch (kind) {
        case RecurrentKind::None:             return "none";
        case RecurrentKind::ShortConv:        return "shortconv";
        case RecurrentKind::Mamba2:           return "mamba2";
        case RecurrentKind::GatedDeltaNet:    return "gated-delta-net";
        case RecurrentKind::UnknownRecurrent: return "unknown-recurrent";
    }
    return "unknown";
}

const char * kv_sharing_name(KvSharing sharing) noexcept {
    switch (sharing) {
        case KvSharing::Unknown:     return "unknown";
        case KvSharing::Shared:      return "shared";
        case KvSharing::Unshared:    return "unshared";
        case KvSharing::LayerReused: return "layer-reused";
    }
    return "unknown";
}

// ---------------------------------------------------------------------------
// Self-contained SHA-256 (FIPS 180-4)
// ---------------------------------------------------------------------------

namespace {

struct Sha256Ctx {
    uint32_t h[8];
    uint8_t  block[64];
    size_t   block_len;
    uint64_t total_len;

    Sha256Ctx() : block_len(0), total_len(0) {
        h[0] = 0x6a09e667u;
        h[1] = 0xbb67ae85u;
        h[2] = 0x3c6ef372u;
        h[3] = 0xa54ff53au;
        h[4] = 0x510e527fu;
        h[5] = 0x9b05688cu;
        h[6] = 0x1f83d9abu;
        h[7] = 0x5be0cd19u;
    }

    static uint32_t rotr(uint32_t x, uint32_t n) {
        return (x >> n) | (x << (32u - n));
    }

    void transform(const uint8_t * p) {
        static const uint32_t k[64] = {
            0x428a2f98u,0x71374491u,0xb5c0fbcfu,0xe9b5dba5u,
            0x3956c25bu,0x59f111f1u,0x923f82a4u,0xab1c5ed5u,
            0xd807aa98u,0x12835b01u,0x243185beu,0x550c7dc3u,
            0x72be5d74u,0x80deb1feu,0x9bdc06a7u,0xc19bf174u,
            0xe49b69c1u,0xefbe4786u,0x0fc19dc6u,0x240ca1ccu,
            0x2de92c6fu,0x4a7484aau,0x5cb0a9dcu,0x76f988dau,
            0x983e5152u,0xa831c66du,0xb00327c8u,0xbf597fc7u,
            0xc6e00bf3u,0xd5a79147u,0x06ca6351u,0x14292967u,
            0x27b70a85u,0x2e1b2138u,0x4d2c6dfcu,0x53380d13u,
            0x650a7354u,0x766a0abbu,0x81c2c92eu,0x92722c85u,
            0xa2bfe8a1u,0xa81a664bu,0xc24b8b70u,0xc76c51a3u,
            0xd192e819u,0xd6990624u,0xf40e3585u,0x106aa070u,
            0x19a4c116u,0x1e376c08u,0x2748774cu,0x34b0bcb5u,
            0x391c0cb3u,0x4ed8aa4au,0x5b9cca4fu,0x682e6ff3u,
            0x748f82eeu,0x78a5636fu,0x84c87814u,0x8cc70208u,
            0x90befffau,0xa4506cebu,0xbef9a3f7u,0xc67178f2u
        };
        uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            w[i] = (static_cast<uint32_t>(p[4 * i]) << 24)
                 | (static_cast<uint32_t>(p[4 * i + 1]) << 16)
                 | (static_cast<uint32_t>(p[4 * i + 2]) << 8)
                 | static_cast<uint32_t>(p[4 * i + 3]);
        }
        for (int i = 16; i < 64; ++i) {
            const uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            const uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = h[0];
        uint32_t b = h[1];
        uint32_t c = h[2];
        uint32_t d = h[3];
        uint32_t e = h[4];
        uint32_t f = h[5];
        uint32_t g = h[6];
        uint32_t hh = h[7];
        for (int i = 0; i < 64; ++i) {
            const uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            const uint32_t ch = (e & f) ^ ((~e) & g);
            const uint32_t temp1 = hh + S1 + ch + k[i] + w[i];
            const uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t temp2 = S0 + maj;
            hh = g;
            g = f;
            f = e;
            e = d + temp1;
            d = c;
            c = b;
            b = a;
            a = temp1 + temp2;
        }
        h[0] += a;
        h[1] += b;
        h[2] += c;
        h[3] += d;
        h[4] += e;
        h[5] += f;
        h[6] += g;
        h[7] += hh;
    }

    void update(const uint8_t * data, size_t len) {
        total_len += static_cast<uint64_t>(len);
        while (len > 0) {
            const size_t take = std::min<size_t>(64u - block_len, len);
            std::memcpy(block + block_len, data, take);
            block_len += take;
            data += take;
            len -= take;
            if (block_len == 64u) {
                transform(block);
                block_len = 0;
            }
        }
    }

    void finish(uint8_t out[32]) {
        const uint64_t bit_len = total_len * 8u;
        uint8_t pad = 0x80u;
        update(&pad, 1u);
        uint8_t zero = 0u;
        while (block_len != 56u) {
            update(&zero, 1u);
        }
        uint8_t len_be[8];
        for (int i = 0; i < 8; ++i) {
            len_be[i] = static_cast<uint8_t>((bit_len >> (56 - 8 * i)) & 0xffu);
        }
        update(len_be, 8u);
        for (int i = 0; i < 8; ++i) {
            out[4 * i]     = static_cast<uint8_t>((h[i] >> 24) & 0xffu);
            out[4 * i + 1] = static_cast<uint8_t>((h[i] >> 16) & 0xffu);
            out[4 * i + 2] = static_cast<uint8_t>((h[i] >> 8) & 0xffu);
            out[4 * i + 3] = static_cast<uint8_t>(h[i] & 0xffu);
        }
    }
};

std::string hex_from_digest(const uint8_t digest[32]) {
    static const char * hex = "0123456789abcdef";
    std::string out;
    out.resize(64u);
    for (size_t i = 0; i < 32u; ++i) {
        out[2 * i]     = hex[(digest[i] >> 4u) & 0x0fu];
        out[2 * i + 1] = hex[digest[i] & 0x0fu];
    }
    return out;
}

} // namespace

std::string sha256_hex(const void * data, size_t len) {
    Sha256Ctx ctx;
    if (len > 0) {
        ctx.update(static_cast<const uint8_t *>(data), len);
    }
    uint8_t digest[32];
    ctx.finish(digest);
    return hex_from_digest(digest);
}

std::string sha256_hex(const std::string & data) {
    return sha256_hex(data.data(), data.size());
}

// ---------------------------------------------------------------------------
// Descriptor validation and predicates
// ---------------------------------------------------------------------------

LayerRange default_core_window(uint32_t n_layer) noexcept {
    LayerRange r;
    if (n_layer < 4u) {
        return r;
    }
    r.begin = n_layer / 4u;
    r.end = (3u * n_layer) / 4u;
    if (r.begin >= r.end || r.end > n_layer) {
        r.begin = 0;
        r.end = 0;
    }
    return r;
}

CatalogStatus validate_descriptor(const ModelDescriptor & desc, std::string * reason) {
    if (normalize_arch_token(desc.arch).empty()) {
        return fail_with(CatalogStatus::InvalidArgument, "missing-architecture", reason);
    }
    if (trim_ascii(desc.model_id).empty()) {
        return fail_with(CatalogStatus::MalformedDescriptor, "missing-model-id", reason);
    }
    const std::string qtag = upper_ascii(trim_ascii(desc.quantization));
    if (qtag.empty()) {
        return fail_with(CatalogStatus::UnsupportedQuantization, "missing-quantization", reason);
    }
    if (!quantization_tag_supported(qtag)) {
        return fail_with(
                CatalogStatus::UnsupportedQuantization,
                "unsupported-quantization:" + desc.quantization,
                reason);
    }
    if (desc.file_type >= 0) {
        const char * nm = quantization_name_from_file_type(desc.file_type);
        if (nm == nullptr) {
            return fail_with(
                    CatalogStatus::UnsupportedQuantization,
                    "unsupported-file-type:" + std::to_string(desc.file_type),
                    reason);
        }
        if (qtag != upper_ascii(nm)) {
            return fail_with(
                    CatalogStatus::MalformedDescriptor,
                    "quantization-file-type-mismatch",
                    reason);
        }
    } else if (desc.file_type < -1) {
        return fail_with(CatalogStatus::MalformedDescriptor, "invalid-file-type", reason);
    }

    if (desc.n_layer == 0u) {
        return fail_with(CatalogStatus::MalformedDescriptor, "missing-n-layer", reason);
    }
    if (desc.n_embd == 0u) {
        return fail_with(CatalogStatus::MalformedDescriptor, "missing-n-embd", reason);
    }
    if (desc.n_head == 0u) {
        return fail_with(CatalogStatus::MalformedDescriptor, "missing-n-head", reason);
    }
    if (desc.head_dim_k == 0u || desc.head_dim_v == 0u) {
        return fail_with(CatalogStatus::MalformedDescriptor, "missing-head-dim", reason);
    }
    if (desc.n_ctx == 0u) {
        return fail_with(CatalogStatus::MalformedDescriptor, "missing-n-ctx", reason);
    }
    if (desc.n_vocab == 0u) {
        return fail_with(CatalogStatus::MalformedDescriptor, "missing-n-vocab", reason);
    }
    if (desc.n_head_kv > desc.n_head) {
        return fail_with(CatalogStatus::MalformedDescriptor, "n-head-kv-exceeds-heads", reason);
    }
    if (!desc.n_head_kv_per_layer.empty()) {
        if (desc.n_head_kv_per_layer.size() != desc.n_layer) {
            return fail_with(CatalogStatus::MalformedDescriptor, "n-head-kv-per-layer-size", reason);
        }
        uint32_t max_kv = 0;
        for (uint32_t v : desc.n_head_kv_per_layer) {
            if (v > desc.n_head) {
                return fail_with(CatalogStatus::MalformedDescriptor, "n-head-kv-exceeds-heads", reason);
            }
            if (v > max_kv) {
                max_kv = v;
            }
        }
        if (max_kv != desc.n_head_kv) {
            return fail_with(CatalogStatus::MalformedDescriptor, "n-head-kv-layer-mismatch", reason);
        }
    }

    if (desc.rope_type != "none" && desc.rope_type != "norm" && desc.rope_type != "neox" &&
        desc.rope_type != "mrope" && desc.rope_type != "imrope" && desc.rope_type != "unknown") {
        return fail_with(CatalogStatus::MalformedDescriptor, "invalid-rope-type", reason);
    }
    if (!std::isfinite(desc.rope_freq_base) || desc.rope_freq_base < 0.0) {
        return fail_with(CatalogStatus::MalformedDescriptor, "invalid-rope-freq-base", reason);
    }
    if (desc.rope_dim > desc.head_dim_k) {
        return fail_with(CatalogStatus::MalformedDescriptor, "rope-dim-exceeds-head-dim", reason);
    }
    if (desc.rope_scaling.empty()) {
        return fail_with(CatalogStatus::MalformedDescriptor, "missing-rope-scaling", reason);
    }
    if (!std::isfinite(desc.final_logit_softcap) || desc.final_logit_softcap < 0.0) {
        return fail_with(CatalogStatus::MalformedDescriptor, "invalid-final-logit-softcap", reason);
    }
    if (desc.n_embd_per_layer > desc.n_embd) {
        return fail_with(CatalogStatus::MalformedDescriptor, "n-embd-per-layer-exceeds-embd", reason);
    }

    if (!desc.swa_pattern.empty()) {
        bool ok = false;
        const std::string norm = normalize_swa_pattern(desc.swa_pattern, &ok);
        if (!ok) {
            return fail_with(CatalogStatus::MalformedDescriptor, "invalid-swa-pattern", reason);
        }
        if (norm.size() != desc.n_layer) {
            return fail_with(CatalogStatus::MalformedDescriptor, "swa-pattern-size", reason);
        }
        if (desc.swa_window == 0u) {
            return fail_with(CatalogStatus::MalformedDescriptor, "swa-pattern-without-window", reason);
        }
    }
    if (desc.shared_kv_layers > desc.n_layer) {
        return fail_with(CatalogStatus::MalformedDescriptor, "shared-kv-layers-out-of-range", reason);
    }
    if (desc.n_kv_layers > desc.n_layer) {
        return fail_with(CatalogStatus::MalformedDescriptor, "n-kv-layers-out-of-range", reason);
    }
    if (desc.n_kv_layers + desc.shared_kv_layers > desc.n_layer) {
        return fail_with(CatalogStatus::MalformedDescriptor, "kv-layer-counts-exceed-layers", reason);
    }
    if (desc.n_attention_layers > desc.n_layer || desc.n_recurrent_layers > desc.n_layer) {
        return fail_with(CatalogStatus::MalformedDescriptor, "layer-type-count-out-of-range", reason);
    }
    if (desc.n_attention_layers + desc.n_recurrent_layers > desc.n_layer) {
        return fail_with(CatalogStatus::MalformedDescriptor, "layer-type-counts-exceed-layers", reason);
    }
    if (desc.full_attention_interval == 0u && desc.n_recurrent_layers > 0u &&
        desc.recurrent_kind == RecurrentKind::GatedDeltaNet) {
        return fail_with(CatalogStatus::MalformedDescriptor, "invalid-full-attention-interval", reason);
    }

    switch (desc.recurrent_kind) {
        case RecurrentKind::None:
        case RecurrentKind::ShortConv:
        case RecurrentKind::Mamba2:
        case RecurrentKind::GatedDeltaNet:
        case RecurrentKind::UnknownRecurrent:
            break;
        default:
            return fail_with(CatalogStatus::MalformedDescriptor, "invalid-recurrent-kind", reason);
    }
    if (desc.recurrent_kind == RecurrentKind::ShortConv && desc.shortconv_l_cache <= 1u) {
        return fail_with(CatalogStatus::MalformedDescriptor, "invalid-shortconv-l-cache", reason);
    }
    if ((desc.recurrent_kind == RecurrentKind::Mamba2 ||
         desc.recurrent_kind == RecurrentKind::GatedDeltaNet) &&
        (desc.ssm_state_size == 0u || desc.ssm_inner_size == 0u || desc.ssm_conv_kernel <= 1u)) {
        return fail_with(CatalogStatus::MalformedDescriptor, "missing-ssm-params", reason);
    }
    if (desc.is_moe) {
        if (desc.n_expert == 0u) {
            return fail_with(CatalogStatus::MalformedDescriptor, "missing-expert-count", reason);
        }
        if (desc.n_expert_used > desc.n_expert) {
            return fail_with(CatalogStatus::MalformedDescriptor, "expert-used-exceeds-count", reason);
        }
    } else if (desc.n_expert != 0u || desc.n_expert_used != 0u) {
        return fail_with(CatalogStatus::MalformedDescriptor, "moe-flag-mismatch", reason);
    }

    if (desc.loop_capable) {
        if (desc.n_layer < 4u) {
            return fail_with(CatalogStatus::MalformedDescriptor, "loop-requires-4-layers", reason);
        }
        if (desc.max_loops < 1u || desc.max_loops > 8u) {
            return fail_with(CatalogStatus::MalformedDescriptor, "invalid-max-loops", reason);
        }
        if (desc.loopable_ranges.empty()) {
            return fail_with(CatalogStatus::MalformedDescriptor, "loop-ranges-empty", reason);
        }
        if (desc.loop_kv_sharing == KvSharing::Unknown) {
            return fail_with(CatalogStatus::MalformedDescriptor, "loop-kv-sharing-unknown", reason);
        }
    } else if (!desc.loopable_ranges.empty()) {
        return fail_with(CatalogStatus::MalformedDescriptor, "loop-ranges-without-capability", reason);
    }
    switch (desc.loop_kv_sharing) {
        case KvSharing::Unknown:
        case KvSharing::Shared:
        case KvSharing::Unshared:
        case KvSharing::LayerReused:
            break;
        default:
            return fail_with(CatalogStatus::MalformedDescriptor, "invalid-kv-sharing", reason);
    }
    {
        uint32_t prev_end = 0;
        bool first = true;
        for (const LayerRange & r : desc.loopable_ranges) {
            if (r.begin >= r.end || r.end > desc.n_layer) {
                return fail_with(CatalogStatus::MalformedDescriptor, "invalid-loop-range", reason);
            }
            if (!first && r.begin < prev_end) {
                return fail_with(CatalogStatus::MalformedDescriptor, "overlapping-or-unsorted-loop-ranges", reason);
            }
            prev_end = r.end;
            first = false;
        }
    }
    if (desc.hop_supported) {
        if (desc.hop_min_window_layers == 0u || desc.hop_max_window_layers < desc.hop_min_window_layers ||
            desc.hop_max_window_layers > desc.n_layer) {
            return fail_with(CatalogStatus::MalformedDescriptor, "invalid-hop-window-range", reason);
        }
        if (!std::isfinite(desc.hop_max_kv_ratio) || desc.hop_max_kv_ratio < 1.0) {
            return fail_with(CatalogStatus::MalformedDescriptor, "invalid-hop-kv-ratio", reason);
        }
    }
    if (!desc.sha256.empty() && !is_hex64(desc.sha256)) {
        return fail_with(CatalogStatus::MalformedDescriptor, "invalid-sha256", reason);
    }
    if (reason) {
        *reason = "OK";
    }
    return CatalogStatus::Ok;
}

bool loopable(const ModelDescriptor & desc) noexcept {
    return desc.loop_capable && !desc.loopable_ranges.empty();
}

bool hop_supported(const ModelDescriptor & desc) noexcept {
    return desc.hop_supported;
}

bool kv_shared(const ModelDescriptor & desc) noexcept {
    return desc.loop_kv_sharing == KvSharing::Shared;
}

bool is_moe(const ModelDescriptor & desc) noexcept {
    return desc.is_moe;
}

bool is_ssm(const ModelDescriptor & desc) noexcept {
    return desc.recurrent_kind == RecurrentKind::Mamba2 ||
           desc.recurrent_kind == RecurrentKind::GatedDeltaNet ||
           desc.recurrent_kind == RecurrentKind::UnknownRecurrent;
}

bool has_recurrent_state(const ModelDescriptor & desc) noexcept {
    return desc.recurrent_kind != RecurrentKind::None;
}

bool is_hybrid(const ModelDescriptor & desc) noexcept {
    return has_recurrent_state(desc) && (desc.n_attention_layers > 0u || desc.n_kv_layers > 0u);
}

CatalogStatus validate_loop_window(
        const ModelDescriptor & desc,
        uint32_t core_start,
        uint32_t core_end,
        std::string * reason) noexcept {
    if (!loopable(desc)) {
        return fail_with(CatalogStatus::UnsupportedLoop, "loop-unsupported-arch", reason);
    }
    if (desc.n_layer < 4u || core_start >= core_end || core_end > desc.n_layer) {
        return fail_with(CatalogStatus::InvalidArgument, "loop-core-bounds-invalid", reason);
    }
    if (reason) {
        *reason = "OK";
    }
    return CatalogStatus::Ok;
}

CatalogStatus validate_hop_window(
        const ModelDescriptor & desc,
        uint32_t first_layer,
        uint32_t last_layer_exclusive,
        bool shared_kv,
        bool gated_kv,
        std::string * reason) noexcept {
    if (!hop_supported(desc)) {
        return fail_with(CatalogStatus::UnsupportedHop, "hop-unsupported-arch", reason);
    }
    if (shared_kv && gated_kv) {
        return fail_with(CatalogStatus::InvalidArgument, "hop-both-kv-modes", reason);
    }
    if (first_layer >= last_layer_exclusive) {
        return fail_with(CatalogStatus::InvalidArgument, "hop-window-empty", reason);
    }
    if (last_layer_exclusive > desc.n_layer) {
        return fail_with(CatalogStatus::InvalidArgument, "hop-window-out-of-range", reason);
    }
    const uint32_t span = last_layer_exclusive - first_layer;
    if (span < desc.hop_min_window_layers || span > desc.hop_max_window_layers) {
        return fail_with(CatalogStatus::InvalidArgument, "hop-window-span", reason);
    }
    if (shared_kv && !desc.hop_shared_kv_allowed) {
        return fail_with(CatalogStatus::UnsupportedHop, "hop-shared-kv-not-allowed", reason);
    }
    if (gated_kv && !desc.hop_gated_kv_allowed) {
        return fail_with(CatalogStatus::UnsupportedHop, "hop-gated-kv-not-allowed", reason);
    }
    if (reason) {
        *reason = "OK";
    }
    return CatalogStatus::Ok;
}

bool hop_window_valid(
        const ModelDescriptor & desc,
        uint32_t first_layer,
        uint32_t last_layer_exclusive,
        bool shared_kv,
        bool gated_kv) noexcept {
    return validate_hop_window(desc, first_layer, last_layer_exclusive, shared_kv, gated_kv, nullptr) ==
           CatalogStatus::Ok;
}

// ---------------------------------------------------------------------------
// Canonical JSON output
// ---------------------------------------------------------------------------

std::string descriptor_canonical_json(const ModelDescriptor & d) {
    std::ostringstream o;
    o.imbue(std::locale::classic());
    o << "{";
    o << "\"arch\":" << json_escape(d.arch);
    o << ",\"model_id\":" << json_escape(d.model_id);
    o << ",\"model_name\":" << json_escape(d.model_name);
    o << ",\"size_label\":" << json_escape(d.size_label);
    o << ",\"quantization\":" << json_escape(d.quantization);
    o << ",\"file_type\":" << json_i32(d.file_type);
    o << ",\"n_layer\":" << json_u32(d.n_layer);
    o << ",\"n_embd\":" << json_u32(d.n_embd);
    o << ",\"n_head\":" << json_u32(d.n_head);
    o << ",\"n_head_kv\":" << json_u32(d.n_head_kv);
    o << ",\"head_dim_k\":" << json_u32(d.head_dim_k);
    o << ",\"head_dim_v\":" << json_u32(d.head_dim_v);
    o << ",\"head_dim_k_swa\":" << json_u32(d.head_dim_k_swa);
    o << ",\"head_dim_v_swa\":" << json_u32(d.head_dim_v_swa);
    o << ",\"n_ctx\":" << json_u32(d.n_ctx);
    o << ",\"n_vocab\":" << json_u32(d.n_vocab);
    o << ",\"n_head_kv_per_layer\":[";
    for (size_t i = 0; i < d.n_head_kv_per_layer.size(); ++i) {
        if (i > 0u) {
            o << ",";
        }
        o << d.n_head_kv_per_layer[i];
    }
    o << "]";
    o << ",\"rope_type\":" << json_escape(d.rope_type);
    o << ",\"rope_freq_base\":" << json_double(d.rope_freq_base);
    o << ",\"rope_dim\":" << json_u32(d.rope_dim);
    o << ",\"rope_scaling\":" << json_escape(d.rope_scaling);
    o << ",\"final_logit_softcap\":" << json_double(d.final_logit_softcap);
    o << ",\"n_embd_per_layer\":" << json_u32(d.n_embd_per_layer);
    o << ",\"swa_window\":" << json_u32(d.swa_window);
    o << ",\"swa_pattern\":" << json_escape(d.swa_pattern);
    o << ",\"shared_kv_layers\":" << json_u32(d.shared_kv_layers);
    o << ",\"n_kv_layers\":" << json_u32(d.n_kv_layers);
    o << ",\"n_attention_layers\":" << json_u32(d.n_attention_layers);
    o << ",\"n_recurrent_layers\":" << json_u32(d.n_recurrent_layers);
    o << ",\"full_attention_interval\":" << json_u32(d.full_attention_interval);
    o << ",\"recurrent_kind\":" << json_escape(recurrent_kind_name(d.recurrent_kind));
    o << ",\"is_moe\":" << json_bool(d.is_moe);
    o << ",\"n_expert\":" << json_u32(d.n_expert);
    o << ",\"n_expert_used\":" << json_u32(d.n_expert_used);
    o << ",\"shortconv_l_cache\":" << json_u32(d.shortconv_l_cache);
    o << ",\"ssm_conv_kernel\":" << json_u32(d.ssm_conv_kernel);
    o << ",\"ssm_group_count\":" << json_u32(d.ssm_group_count);
    o << ",\"ssm_inner_size\":" << json_u32(d.ssm_inner_size);
    o << ",\"ssm_state_size\":" << json_u32(d.ssm_state_size);
    o << ",\"ssm_dt_rank\":" << json_u32(d.ssm_dt_rank);
    o << ",\"loop_capable\":" << json_bool(d.loop_capable);
    o << ",\"max_loops\":" << json_u32(d.max_loops);
    o << ",\"supports_heun_rk2\":" << json_bool(d.supports_heun_rk2);
    o << ",\"supports_norm_match\":" << json_bool(d.supports_norm_match);
    o << ",\"final_pass_state_commit\":" << json_bool(d.final_pass_state_commit);
    o << ",\"loopable_ranges\":[";
    for (size_t i = 0; i < d.loopable_ranges.size(); ++i) {
        if (i > 0u) {
            o << ",";
        }
        o << "{\"begin\":" << d.loopable_ranges[i].begin
          << ",\"end\":" << d.loopable_ranges[i].end << "}";
    }
    o << "]";
    o << ",\"hop_supported\":" << json_bool(d.hop_supported);
    o << ",\"hop_min_window_layers\":" << json_u32(d.hop_min_window_layers);
    o << ",\"hop_max_window_layers\":" << json_u32(d.hop_max_window_layers);
    o << ",\"hop_shared_kv_allowed\":" << json_bool(d.hop_shared_kv_allowed);
    o << ",\"hop_gated_kv_allowed\":" << json_bool(d.hop_gated_kv_allowed);
    o << ",\"hop_max_kv_ratio\":" << json_double(d.hop_max_kv_ratio);
    o << ",\"loop_kv_sharing\":" << json_escape(kv_sharing_name(d.loop_kv_sharing));
    o << ",\"layer_kv_reuse\":" << json_bool(d.layer_kv_reuse);
    o << ",\"generic_fallback\":" << json_bool(d.generic_fallback);
    o << ",\"source_path\":" << json_obs_string(d.source_path);
    o << ",\"file_size_bytes\":" << json_u64(d.file_size_bytes);
    o << ",\"sha256\":" << json_obs_string(d.sha256);
    o << "}";
    return o.str();
}

std::string descriptor_sha256(const ModelDescriptor & desc) {
    return sha256_hex(descriptor_canonical_json(desc));
}

// ---------------------------------------------------------------------------
// ModelCatalog
// ---------------------------------------------------------------------------

ModelCatalog ModelCatalog::with_builtins() {
    return builtin_catalog();
}

const ModelCatalog & builtin_catalog() {
    static const ModelCatalog instance = make_builtin_catalog();
    return instance;
}

const ModelDescriptor * lookup_builtin(const std::string & arch_or_alias) {
    return builtin_catalog().find(arch_or_alias);
}

Resolution resolve_metadata(const RawMetadata & meta) {
    return builtin_catalog().resolve_metadata(meta);
}

const CatalogEntry * ModelCatalog::find_entry(const std::string & arch_or_alias) const {
    const std::string key = normalize_arch_token(arch_or_alias);
    if (key.empty()) {
        return nullptr;
    }
    for (const CatalogEntry & e : entries_) {
        if (normalize_arch_token(e.descriptor.arch) == key) {
            return &e;
        }
        for (const std::string & alias : e.aliases) {
            if (normalize_arch_token(alias) == key) {
                return &e;
            }
        }
    }
    return nullptr;
}

const ModelDescriptor * ModelCatalog::find(const std::string & arch_or_alias) const {
    const CatalogEntry * e = find_entry(arch_or_alias);
    return e ? &e->descriptor : nullptr;
}

CatalogStatus ModelCatalog::add_model(
        const ModelDescriptor & desc,
        const std::vector<std::string> & aliases,
        std::string * reason) {
    std::string vreason;
    const CatalogStatus vst = validate_descriptor(desc, &vreason);
    if (vst != CatalogStatus::Ok) {
        if (reason) {
            *reason = vreason;
        }
        return vst;
    }
    const std::string canonical = normalize_arch_token(desc.arch);
    if (find_entry(canonical) != nullptr) {
        return fail_with(CatalogStatus::DuplicateRegistration, "duplicate-arch:" + canonical, reason);
    }
    std::vector<std::string> normalized_aliases;
    normalized_aliases.reserve(aliases.size());
    for (const std::string & raw_alias : aliases) {
        const std::string alias = normalize_arch_token(raw_alias);
        if (alias.empty()) {
            return fail_with(CatalogStatus::InvalidArgument, "empty-alias", reason);
        }
        if (alias == canonical) {
            continue;
        }
        if (find_entry(alias) != nullptr ||
            std::find(normalized_aliases.begin(), normalized_aliases.end(), alias) != normalized_aliases.end()) {
            return fail_with(CatalogStatus::DuplicateRegistration, "duplicate-alias:" + alias, reason);
        }
        normalized_aliases.push_back(alias);
    }
    std::sort(normalized_aliases.begin(), normalized_aliases.end());
    CatalogEntry e;
    e.descriptor = desc;
    e.aliases = std::move(normalized_aliases);
    entries_.push_back(std::move(e));
    if (reason) {
        *reason = "OK";
    }
    return CatalogStatus::Ok;
}

CatalogStatus ModelCatalog::add_alias(
        const std::string & alias,
        const std::string & target_arch_or_alias,
        std::string * reason) {
    const std::string norm_alias = normalize_arch_token(alias);
    if (norm_alias.empty()) {
        return fail_with(CatalogStatus::InvalidArgument, "empty-alias", reason);
    }
    const std::string target_key = normalize_arch_token(target_arch_or_alias);
    if (target_key.empty()) {
        return fail_with(CatalogStatus::InvalidArgument, "missing-target-arch", reason);
    }
    if (find_entry(norm_alias) != nullptr) {
        return fail_with(CatalogStatus::DuplicateRegistration, "duplicate-alias:" + norm_alias, reason);
    }
    for (CatalogEntry & e : entries_) {
        bool matches = normalize_arch_token(e.descriptor.arch) == target_key;
        if (!matches) {
            for (const std::string & a : e.aliases) {
                if (normalize_arch_token(a) == target_key) {
                    matches = true;
                    break;
                }
            }
        }
        if (matches) {
            e.aliases.push_back(norm_alias);
            std::sort(e.aliases.begin(), e.aliases.end());
            if (reason) {
                *reason = "OK";
            }
            return CatalogStatus::Ok;
        }
    }
    return fail_with(CatalogStatus::UnknownArchitecture, "unknown-target-arch:" + target_key, reason);
}

std::vector<std::string> ModelCatalog::canonical_archs() const {
    std::vector<std::string> out;
    out.reserve(entries_.size());
    for (const CatalogEntry & e : entries_) {
        out.push_back(e.descriptor.arch);
    }
    std::sort(out.begin(), out.end());
    return out;
}

std::vector<std::string> ModelCatalog::aliases_for(const std::string & arch_or_alias) const {
    const CatalogEntry * e = find_entry(arch_or_alias);
    if (e == nullptr) {
        return {};
    }
    std::vector<std::string> out = e->aliases;
    std::sort(out.begin(), out.end());
    return out;
}

Resolution ModelCatalog::resolve_metadata(const RawMetadata & meta) const {
    Resolution res;
    auto fail = [&res](CatalogStatus st, const std::string & detail) -> Resolution {
        res.status = st;
        res.reason = "NODATA:" + detail;
        res.matched_builtin = false;
        res.generic_fallback = false;
        return res;
    };

    const std::string arch = normalize_arch_token(meta.architecture);
    if (arch.empty()) {
        return fail(CatalogStatus::InvalidArgument, "missing-architecture");
    }
    std::string common_reason;
    const CatalogStatus common_st = validate_meta_common(meta, &common_reason);
    if (common_st != CatalogStatus::Ok) {
        if (!common_reason.empty() && common_reason.rfind("NODATA:", 0) == 0) {
            res.status = common_st;
            res.reason = common_reason;
            return res;
        }
        return fail(common_st, "invalid-metadata");
    }

    std::string resolved_quant;
    int32_t resolved_file_type = -1;
    bool quant_present = false;
    std::string quant_reason;
    const CatalogStatus qst = resolve_meta_quantization(
            meta, &resolved_quant, &resolved_file_type, &quant_present, &quant_reason);
    if (qst != CatalogStatus::Ok) {
        if (!quant_reason.empty() && quant_reason.rfind("NODATA:", 0) == 0) {
            res.status = qst;
            res.reason = quant_reason;
            return res;
        }
        return fail(qst, "quantization-resolution");
    }

    const CatalogEntry * entry = find_entry(arch);
    if (entry != nullptr) {
        ModelDescriptor d = entry->descriptor;
        auto mismatch = [&](const char * field) -> Resolution {
            return fail(CatalogStatus::MetadataConflict, std::string("metadata-mismatch:") + field);
        };

        if (quant_present) {
            if (resolved_quant != upper_ascii(d.quantization)) {
                return mismatch("quantization");
            }
            if (meta.file_type.has_value() && *meta.file_type != d.file_type) {
                return mismatch("file-type");
            }
        }
        if (!u32_matches(meta.n_layer, d.n_layer)) {
            return mismatch("n-layer");
        }
        if (!u32_matches(meta.n_embd, d.n_embd)) {
            return mismatch("n-embd");
        }
        if (!u32_matches(meta.n_head, d.n_head)) {
            return mismatch("n-head");
        }
        if (meta.n_head_kv.has_value() && *meta.n_head_kv != d.n_head_kv) {
            return mismatch("n-head-kv");
        }
        if (!u32_matches(meta.head_dim_k, d.head_dim_k)) {
            return mismatch("head-dim-k");
        }
        if (!u32_matches(meta.head_dim_v, d.head_dim_v)) {
            return mismatch("head-dim-v");
        }
        if (!u32_matches(meta.head_dim_k_swa, d.head_dim_k_swa)) {
            return mismatch("head-dim-k-swa");
        }
        if (!u32_matches(meta.head_dim_v_swa, d.head_dim_v_swa)) {
            return mismatch("head-dim-v-swa");
        }
        if (!u32_matches(meta.n_ctx, d.n_ctx)) {
            return mismatch("n-ctx");
        }
        if (!u32_matches(meta.n_vocab, d.n_vocab)) {
            return mismatch("n-vocab");
        }
        if (meta.rope_freq_base.has_value() && !double_matches(meta.rope_freq_base, d.rope_freq_base)) {
            return mismatch("rope-freq-base");
        }
        if (meta.rope_type.has_value()) {
            const std::string rt = normalize_arch_token(*meta.rope_type);
            if (!rt.empty() && rt != d.rope_type) {
                return mismatch("rope-type");
            }
        }
        if (!u32_matches(meta.rope_dim, d.rope_dim)) {
            return mismatch("rope-dim");
        }
        if (meta.final_logit_softcap.has_value() &&
            !double_matches(meta.final_logit_softcap, d.final_logit_softcap)) {
            return mismatch("final-logit-softcap");
        }
        if (!u32_matches(meta.n_embd_per_layer, d.n_embd_per_layer)) {
            return mismatch("n-embd-per-layer");
        }
        if (!u32_matches(meta.swa_window, d.swa_window)) {
            return mismatch("swa-window");
        }
        if (meta.swa_pattern.has_value() && !meta.swa_pattern->empty()) {
            bool ok = false;
            const std::string norm = normalize_swa_pattern(*meta.swa_pattern, &ok);
            if (!ok) {
                return fail(CatalogStatus::MalformedDescriptor, "invalid-swa-pattern");
            }
            if (norm != d.swa_pattern) {
                return mismatch("swa-pattern");
            }
        }
        if (meta.shared_kv_layers.has_value() && *meta.shared_kv_layers != d.shared_kv_layers) {
            return mismatch("shared-kv-layers");
        }
        if (meta.full_attention_interval.has_value() &&
            *meta.full_attention_interval != d.full_attention_interval) {
            return mismatch("full-attention-interval");
        }
        if (!u32_matches(meta.shortconv_l_cache, d.shortconv_l_cache)) {
            return mismatch("shortconv-l-cache");
        }
        if (!u32_matches(meta.ssm_conv_kernel, d.ssm_conv_kernel)) {
            return mismatch("ssm-conv-kernel");
        }
        if (!u32_matches(meta.ssm_group_count, d.ssm_group_count)) {
            return mismatch("ssm-group-count");
        }
        if (!u32_matches(meta.ssm_inner_size, d.ssm_inner_size)) {
            return mismatch("ssm-inner-size");
        }
        if (!u32_matches(meta.ssm_state_size, d.ssm_state_size)) {
            return mismatch("ssm-state-size");
        }
        if (!u32_matches(meta.ssm_dt_rank, d.ssm_dt_rank)) {
            return mismatch("ssm-dt-rank");
        }
        if (meta.expert_count.has_value() && *meta.expert_count != d.n_expert) {
            return mismatch("expert-count");
        }
        if (meta.expert_used_count.has_value() && *meta.expert_used_count != d.n_expert_used) {
            return mismatch("expert-used-count");
        }
        if (!meta.n_head_kv_per_layer.empty()) {
            if (!d.n_head_kv_per_layer.empty()) {
                if (meta.n_head_kv_per_layer != d.n_head_kv_per_layer) {
                    return mismatch("n-head-kv-per-layer");
                }
            } else {
                for (uint32_t v : meta.n_head_kv_per_layer) {
                    if (v != d.n_head_kv) {
                        return mismatch("n-head-kv-per-layer");
                    }
                }
            }
        }

        if (meta.name.has_value() && !meta.name->empty()) {
            d.model_name = *meta.name;
        }
        if (meta.size_label.has_value() && !meta.size_label->empty()) {
            d.size_label = *meta.size_label;
        }
        if (meta.source_path.has_value()) {
            d.source_path = *meta.source_path;
        }
        if (meta.file_size_bytes.has_value()) {
            d.file_size_bytes = *meta.file_size_bytes;
        }
        if (meta.sha256.has_value()) {
            d.sha256 = *meta.sha256;
        }
        std::string vreason;
        const CatalogStatus vst = validate_descriptor(d, &vreason);
        if (vst != CatalogStatus::Ok) {
            return fail(vst, "resolved-descriptor-invalid");
        }
        res.status = CatalogStatus::Ok;
        res.reason = "OK";
        res.descriptor = std::move(d);
        res.matched_builtin = true;
        res.generic_fallback = false;
        return res;
    }

    // Unseen architecture: conservative metadata-only generic fallback.
    if (!meta.n_layer.has_value()) {
        return fail(CatalogStatus::InsufficientMetadata, "missing-n-layer");
    }
    if (!meta.n_embd.has_value()) {
        return fail(CatalogStatus::InsufficientMetadata, "missing-n-embd");
    }
    if (!meta.n_head.has_value()) {
        return fail(CatalogStatus::InsufficientMetadata, "missing-n-head");
    }
    if (!meta.n_ctx.has_value()) {
        return fail(CatalogStatus::InsufficientMetadata, "missing-n-ctx");
    }
    if (!meta.n_vocab.has_value()) {
        return fail(CatalogStatus::InsufficientMetadata, "missing-n-vocab");
    }
    if (!quant_present) {
        return fail(CatalogStatus::InsufficientMetadata, "missing-quantization");
    }
    if (*meta.n_layer == 0u || *meta.n_embd == 0u || *meta.n_ctx == 0u || *meta.n_vocab == 0u) {
        return fail(CatalogStatus::MalformedDescriptor, "zero-required-geometry");
    }
    const uint32_t n_layer = *meta.n_layer;
    const uint32_t n_embd = *meta.n_embd;
    const uint32_t n_head = *meta.n_head;
    if (n_head == 0u) {
        return fail(CatalogStatus::MalformedDescriptor, "invalid-n-head");
    }

    uint32_t head_dim_k = 0;
    uint32_t head_dim_v = 0;
    if (meta.head_dim_k.has_value()) {
        head_dim_k = *meta.head_dim_k;
    } else {
        if (n_embd % n_head != 0u) {
            return fail(CatalogStatus::MalformedDescriptor, "non-integer-head-dim");
        }
        head_dim_k = n_embd / n_head;
    }
    if (meta.head_dim_v.has_value()) {
        head_dim_v = *meta.head_dim_v;
    } else {
        head_dim_v = head_dim_k;
    }

    uint32_t n_head_kv = n_head;
    std::vector<uint32_t> kv_per_layer = meta.n_head_kv_per_layer;
    if (!kv_per_layer.empty()) {
        if (kv_per_layer.size() != n_layer) {
            return fail(CatalogStatus::MalformedDescriptor, "n-head-kv-per-layer-size");
        }
        uint32_t mx = 0;
        for (uint32_t v : kv_per_layer) {
            if (v > n_head) {
                return fail(CatalogStatus::MalformedDescriptor, "n-head-kv-exceeds-heads");
            }
            if (v > mx) {
                mx = v;
            }
        }
        n_head_kv = mx;
        if (meta.n_head_kv.has_value() && *meta.n_head_kv != mx) {
            return fail(CatalogStatus::MalformedDescriptor, "n-head-kv-layer-mismatch");
        }
    } else if (meta.n_head_kv.has_value()) {
        if (*meta.n_head_kv > n_head) {
            return fail(CatalogStatus::MalformedDescriptor, "n-head-kv-exceeds-heads");
        }
        n_head_kv = *meta.n_head_kv;
    }

    ModelDescriptor d;
    d.arch = arch;
    d.model_id = (meta.name.has_value() && !trim_ascii(*meta.name).empty())
            ? trim_ascii(*meta.name)
            : arch;
    d.model_name = meta.name.value_or("");
    d.size_label = meta.size_label.value_or("");
    d.quantization = resolved_quant;
    d.file_type = resolved_file_type;
    d.n_layer = n_layer;
    d.n_embd = n_embd;
    d.n_head = n_head;
    d.n_head_kv = n_head_kv;
    d.head_dim_k = head_dim_k;
    d.head_dim_v = head_dim_v;
    d.head_dim_k_swa = meta.head_dim_k_swa.value_or(0u);
    d.head_dim_v_swa = meta.head_dim_v_swa.value_or(0u);
    d.n_ctx = *meta.n_ctx;
    d.n_vocab = *meta.n_vocab;
    d.n_head_kv_per_layer = kv_per_layer;
    if (meta.rope_type.has_value() && !trim_ascii(*meta.rope_type).empty()) {
        d.rope_type = normalize_arch_token(*meta.rope_type);
    } else {
        d.rope_type = "unknown";
    }
    d.rope_freq_base = meta.rope_freq_base.value_or(0.0);
    d.rope_dim = meta.rope_dim.value_or(0u);
    d.rope_scaling = (meta.rope_scaling.has_value() && !meta.rope_scaling->empty())
            ? *meta.rope_scaling
            : "none";
    d.final_logit_softcap = meta.final_logit_softcap.value_or(0.0);
    d.n_embd_per_layer = meta.n_embd_per_layer.value_or(0u);
    d.swa_window = meta.swa_window.value_or(0u);
    if (meta.swa_pattern.has_value() && !meta.swa_pattern->empty()) {
        bool ok = false;
        d.swa_pattern = normalize_swa_pattern(*meta.swa_pattern, &ok);
        if (!ok || d.swa_pattern.size() != n_layer) {
            return fail(CatalogStatus::MalformedDescriptor, "swa-pattern-size");
        }
    }
    d.shared_kv_layers = meta.shared_kv_layers.value_or(0u);
    if (d.shared_kv_layers > n_layer) {
        return fail(CatalogStatus::MalformedDescriptor, "shared-kv-layers-out-of-range");
    }
    d.layer_kv_reuse = d.shared_kv_layers > 0u;
    d.n_kv_layers = n_layer - d.shared_kv_layers;
    d.n_attention_layers = n_layer;
    if (!kv_per_layer.empty()) {
        uint32_t attn = 0;
        for (uint32_t v : kv_per_layer) {
            if (v > 0u) {
                ++attn;
            }
        }
        d.n_attention_layers = attn;
        d.n_kv_layers = attn >= d.shared_kv_layers ? attn - d.shared_kv_layers : 0u;
    }
    d.n_recurrent_layers = 0;
    d.full_attention_interval = meta.full_attention_interval.value_or(0u);
    d.shortconv_l_cache = meta.shortconv_l_cache.value_or(0u);
    d.ssm_conv_kernel = meta.ssm_conv_kernel.value_or(0u);
    d.ssm_group_count = meta.ssm_group_count.value_or(0u);
    d.ssm_inner_size = meta.ssm_inner_size.value_or(0u);
    d.ssm_state_size = meta.ssm_state_size.value_or(0u);
    d.ssm_dt_rank = meta.ssm_dt_rank.value_or(0u);
    if (d.shortconv_l_cache > 1u) {
        d.recurrent_kind = RecurrentKind::ShortConv;
    } else if (d.ssm_state_size > 0u || d.ssm_inner_size > 0u || d.ssm_conv_kernel > 0u ||
               d.ssm_group_count > 0u || d.ssm_dt_rank > 0u) {
        d.recurrent_kind = RecurrentKind::UnknownRecurrent;
    }
    if (d.recurrent_kind != RecurrentKind::None && !kv_per_layer.empty()) {
        uint32_t non_attn = 0;
        for (uint32_t v : kv_per_layer) {
            if (v == 0u) {
                ++non_attn;
            }
        }
        d.n_recurrent_layers = non_attn;
    }
    if (meta.expert_count.has_value()) {
        d.n_expert = *meta.expert_count;
        d.n_expert_used = meta.expert_used_count.value_or(0u);
        d.is_moe = d.n_expert > 0u;
        if (!d.is_moe && d.n_expert_used != 0u) {
            return fail(CatalogStatus::MalformedDescriptor, "expert-used-without-count");
        }
    } else if (meta.expert_used_count.has_value()) {
        return fail(CatalogStatus::MalformedDescriptor, "expert-used-without-count");
    }
    d.loop_capable = false;
    d.max_loops = 1u;
    d.supports_heun_rk2 = false;
    d.supports_norm_match = false;
    d.final_pass_state_commit = false;
    d.hop_supported = false;
    d.hop_min_window_layers = 0u;
    d.hop_max_window_layers = 0u;
    d.hop_shared_kv_allowed = false;
    d.hop_gated_kv_allowed = false;
    d.hop_max_kv_ratio = 1.25;
    d.loop_kv_sharing = KvSharing::Unknown;
    d.generic_fallback = true;
    d.source_path = meta.source_path.value_or("");
    d.file_size_bytes = meta.file_size_bytes.value_or(0u);
    d.sha256 = meta.sha256.value_or("");

    std::string vreason;
    const CatalogStatus vst = validate_descriptor(d, &vreason);
    if (vst != CatalogStatus::Ok) {
        return fail(vst, "generic-fallback-invalid");
    }
    res.status = CatalogStatus::Ok;
    res.reason = "OK";
    res.descriptor = std::move(d);
    res.matched_builtin = false;
    res.generic_fallback = true;
    return res;
}

std::string ModelCatalog::canonical_json() const {
    std::vector<const CatalogEntry *> sorted;
    sorted.reserve(entries_.size());
    for (const CatalogEntry & e : entries_) {
        sorted.push_back(&e);
    }
    std::sort(sorted.begin(), sorted.end(), [](const CatalogEntry * a, const CatalogEntry * b) {
        return a->descriptor.arch < b->descriptor.arch;
    });
    std::ostringstream o;
    o.imbue(std::locale::classic());
    o << "{\"entries\":[";
    for (size_t i = 0; i < sorted.size(); ++i) {
        if (i > 0u) {
            o << ",";
        }
        const CatalogEntry & e = *sorted[i];
        o << "{\"arch\":" << json_escape(e.descriptor.arch);
        o << ",\"aliases\":[";
        std::vector<std::string> al = e.aliases;
        std::sort(al.begin(), al.end());
        for (size_t j = 0; j < al.size(); ++j) {
            if (j > 0u) {
                o << ",";
            }
            o << json_escape(al[j]);
        }
        o << "]";
        o << ",\"descriptor\":" << descriptor_canonical_json(e.descriptor);
        o << "}";
    }
    o << "]}";
    return o.str();
}

std::string ModelCatalog::sha256_digest() const {
    return sha256_hex(canonical_json());
}

} // namespace catalog
} // namespace cyber_llama
