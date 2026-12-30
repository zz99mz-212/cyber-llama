// cyber_llama_capability_audit.cpp
//
// Bounded deterministic five-model capability/conformance audit for cyber-llama.
//
// Metadata-only evidence tool: it reads GGUF headers/metadata/tokenizer tables
// from the five local model files, composes the completed cyber-llama metadata
// seams (gguf_probe, gguf_vocab, model_catalog, dynamic_arch,
// fleet_conformance, model_onboarding), introspects the existing
// build/bin/libllama.so ABI surface, and seals a canonical JSON receipt with a
// SHA-256 payload digest.
//
// It never loads model weights, never runs inference, never touches a GPU or
// the network, and claims no quality or throughput number. Missing data is
// typed NODATA:<reason>; nothing is fabricated.
//
// Owned by subagent R297. New file only: no existing ABI/CMake/docs are edited.
//
// Usage:
//   cyber_llama_capability_audit --models-root DIR [--repo-root DIR]
//       [--receipt FILE] [--hash-scope full|header|none] [--json] [--quiet]
//   cyber_llama_capability_audit --verify-receipt FILE
//
// Exit codes:
//   0  audit receipt sealed (or receipt verified)
//   1  invalid arguments
//   2  receipt tamper / digest mismatch
//   3  malformed receipt
//   4  internal seal check failed or receipt IO error
//   5  receipt file unavailable
//   6  --require-abi-ok was set and the ABI surface is not OK

#include "cyber_llama/dynamic_arch.hpp"
#include "cyber_llama/fleet_conformance.hpp"
#include "cyber_llama/gguf_probe.hpp"
#include "cyber_llama/gguf_vocab.hpp"
#include "cyber_llama/model_catalog.hpp"
#include "cyber_llama/model_onboarding.hpp"
#include "cyber_llama/model_provenance.hpp"

#include <algorithm>
#include <cctype>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <fstream>
#include <iomanip>
#include <initializer_list>
#include <limits>
#include <locale>
#include <map>
#include <optional>
#include <set>
#include <sstream>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {

// ---------------------------------------------------------------------------
// Constants
// ---------------------------------------------------------------------------

constexpr const char * kToolName = "cyber-llama-capability-audit";
constexpr const char * kReceiptSchema = "cyber-llama.capability-audit.v2";
constexpr const char * kToolSourceRel =
        "tools/cyber-llama-capability-audit/cyber_llama_capability_audit.cpp";
constexpr const char * kDefaultAbiHeaderRel = "include/cyber_llama_ext.h";
constexpr const char * kDefaultAbiSourceRel = "src/cyber_llama_ext.cpp";
constexpr const char * kDefaultAbiBinaryRel = "build/bin/libllama.so";

// Bounded reads. The GGUF metadata table is a small fraction of each file;
// tensor payload bytes are never requested.
constexpr uint64_t kProbeBytes = 128ULL * 1024ULL * 1024ULL;
constexpr uint64_t kVocabHardCap = 256ULL * 1024ULL * 1024ULL;
constexpr uint64_t kHeaderHashBytes = 16ULL * 1024ULL * 1024ULL;
// Bounded whole-object read for ABI introspection (shared library only).
constexpr uint64_t kAbiBinaryHardCap = 2ULL * 1024ULL * 1024ULL * 1024ULL;

// ---------------------------------------------------------------------------
// Small string helpers
// ---------------------------------------------------------------------------

std::string trim_ascii(const std::string & s) {
    size_t b = 0;
    size_t e = s.size();
    while (b < e && (s[b] == ' ' || s[b] == '\t' || s[b] == '\r' || s[b] == '\n')) {
        ++b;
    }
    while (e > b && (s[e - 1] == ' ' || s[e - 1] == '\t' || s[e - 1] == '\r' ||
                     s[e - 1] == '\n')) {
        --e;
    }
    return s.substr(b, e - b);
}

std::string lower_ascii(std::string s) {
    for (char & c : s) {
        if (c >= 'A' && c <= 'Z') {
            c = static_cast<char>(c - 'A' + 'a');
        }
    }
    return s;
}

bool starts_with(const std::string & s, const char * prefix) {
    const size_t n = std::strlen(prefix);
    return s.size() >= n && s.compare(0, n, prefix) == 0;
}

std::string basename_of(const std::string & path) {
    const size_t pos = path.find_last_of('/');
    return pos == std::string::npos ? path : path.substr(pos + 1);
}

std::string truncate_text(const std::string & s, size_t max_bytes) {
    if (s.size() <= max_bytes) {
        return s;
    }
    return s.substr(0, max_bytes) + "...";
}

// ---------------------------------------------------------------------------
// Deterministic JSON emitter (insertion order is the canonical order)
// ---------------------------------------------------------------------------

std::string json_escape(std::string_view in) {
    std::string out;
    out.reserve(in.size() + 8);
    for (const unsigned char c : in) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20u) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", c);
                    out += buf;
                } else {
                    out.push_back(static_cast<char>(c));
                }
        }
    }
    return out;
}

std::string jstr(std::string_view s) {
    return "\"" + json_escape(s) + "\"";
}

std::string jbool(bool v) {
    return v ? "true" : "false";
}

std::string ju64(uint64_t v) {
    return std::to_string(v);
}

std::string ji64(int64_t v) {
    return std::to_string(v);
}

std::string jd(double v) {
    if (!std::isfinite(v)) {
        return jstr("NODATA:non-finite");
    }
    if (v == std::floor(v) && std::fabs(v) < 9.0e15) {
        return std::to_string(static_cast<long long>(v));
    }
    char buf[48];
    std::snprintf(buf, sizeof(buf), "%.9g", v);
    return buf;
}

std::string jopt_u64(const std::optional<uint64_t> & v) {
    return v.has_value() ? ju64(*v) : jstr("NODATA:missing");
}

std::string jopt_u32(const std::optional<uint32_t> & v) {
    return v.has_value() ? ju64(*v) : jstr("NODATA:missing");
}

std::string jopt_str(const std::optional<std::string> & v) {
    return v.has_value() ? jstr(*v) : jstr("NODATA:missing");
}

std::string jopt_bool(const std::optional<bool> & v) {
    return v.has_value() ? jbool(*v) : jstr("NODATA:missing");
}

std::string jarr(const std::vector<std::string> & items) {
    std::string out = "[";
    for (size_t i = 0; i < items.size(); ++i) {
        if (i != 0) {
            out.push_back(',');
        }
        out += items[i];
    }
    out.push_back(']');
    return out;
}

class JObject {
public:
    JObject & add(std::string key, std::string value) {
        fields_.emplace_back(std::move(key), std::move(value));
        return *this;
    }

    std::string str() const {
        std::string out = "{";
        for (size_t i = 0; i < fields_.size(); ++i) {
            if (i != 0) {
                out.push_back(',');
            }
            out += jstr(fields_[i].first);
            out.push_back(':');
            out += fields_[i].second;
        }
        out.push_back('}');
        return out;
    }

private:
    std::vector<std::pair<std::string, std::string>> fields_;
};

// ---------------------------------------------------------------------------
// Bounded file helpers
// ---------------------------------------------------------------------------

bool read_file_text(const std::string & path, std::string * out) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        return false;
    }
    std::ostringstream ss;
    ss << in.rdbuf();
    if (in.bad()) {
        return false;
    }
    *out = ss.str();
    return true;
}

// Joins a repo root with a relative path; absolute paths pass through.
std::string resolve_path(const std::string & root, const std::string & path) {
    if (!path.empty() && path[0] == '/') {
        return path;
    }
    return root.empty() ? path : root + "/" + path;
}

std::optional<uint64_t> file_size_bytes(const std::string & path) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in) {
        return std::nullopt;
    }
    const std::streamoff end = in.tellg();
    if (end < 0) {
        return std::nullopt;
    }
    return static_cast<uint64_t>(end);
}

bool read_front_bytes(const std::string & path, uint64_t count,
                      std::vector<uint8_t> * out) {
    if (count == 0 || count > kVocabHardCap) {
        return false;
    }
    std::FILE * f = std::fopen(path.c_str(), "rb");
    if (f == nullptr) {
        return false;
    }
    out->assign(static_cast<size_t>(count), 0);
    const size_t got = std::fread(out->data(), 1, out->size(), f);
    const bool io_error = std::ferror(f) != 0;
    std::fclose(f);
    if (io_error || got != out->size()) {
        out->clear();
        return false;
    }
    return true;
}

enum class HashScope { Full, Header, None };

const char * hash_scope_name(HashScope scope) {
    switch (scope) {
        case HashScope::Full: return "full-file";
        case HashScope::Header: return "header-bounded";
        case HashScope::None: return "none";
    }
    return "none";
}

struct FileHash {
    bool ok = false;
    std::string sha256;
    uint64_t bytes = 0;
    std::string reason = "NODATA:not-computed";
};

FileHash hash_model_file(const std::string & path, uint64_t file_size,
                         HashScope scope) {
    FileHash out;
    if (scope == HashScope::None) {
        out.reason = "NODATA:hash-scope-none";
        return out;
    }
    cyber_llama::model_provenance::ProvenanceLimits limits;
    cyber_llama::model_provenance::HashResult result;
    cyber_llama::model_provenance::ProvenanceStatus st =
            cyber_llama::model_provenance::ProvenanceStatus::InvalidArgument;
    if (scope == HashScope::Full) {
        st = cyber_llama::model_provenance::hash_file(path, limits, &result);
    } else {
        const uint64_t len = std::min(file_size, kHeaderHashBytes);
        st = cyber_llama::model_provenance::hash_file_segment(
                path, 0, len, limits, &result);
    }
    out.bytes = result.bytes_hashed;
    out.sha256 = result.sha256;
    out.ok = st == cyber_llama::model_provenance::ProvenanceStatus::Ok;
    out.reason = out.ok ? "OK" : result.reason;
    return out;
}

// ---------------------------------------------------------------------------
// Model inventory
// ---------------------------------------------------------------------------

struct ModelSpec {
    const char * key;
    const char * display;
    const char * rel_path;
};

// Deterministic declared order; relative to --models-root.
const ModelSpec kModelSpecs[] = {
    {"lfm2.5-1.2b", "LFM2.5-1.2B-Instruct",
     "lmstudio-community/LFM2.5-1.2B-Instruct-GGUF/LFM2.5-1.2B-Instruct-Q8_0.gguf"},
    {"nemotron-3-nano-4b", "NVIDIA-Nemotron-3-Nano-4B",
     "lmstudio-community/NVIDIA-Nemotron-3-Nano-4B-GGUF/NVIDIA-Nemotron-3-Nano-4B-Q8_0.gguf"},
    {"rnj-1", "rnj-1-instruct",
     "lmstudio-community/rnj-1-instruct-GGUF/rnj-1-instruct-Q4_K_M.gguf"},
    {"gemma-4-e4b", "Gemma-4-E4B-it",
     "lmstudio-community/gemma-4-E4B-it-GGUF/gemma-4-E4B-it-Q4_K_M.gguf"},
    {"qwen3.5-9b", "Qwen3.5-9B",
     "lmstudio-community/Qwen3.5-9B-GGUF/Qwen3.5-9B-Q4_K_M.gguf"},
};

constexpr size_t kModelCount = sizeof(kModelSpecs) / sizeof(kModelSpecs[0]);

// ---------------------------------------------------------------------------
// GGUF metadata lookup helpers (bounded probe view only)
// ---------------------------------------------------------------------------

using cyber_llama::gguf_probe::CapabilityDescriptor;
using cyber_llama::gguf_probe::GgufType;
using cyber_llama::gguf_probe::GgufValue;
using cyber_llama::gguf_probe::ProbeResult;

const GgufValue * find_meta(const ProbeResult & probe, const std::string & key) {
    for (const auto & entry : probe.metadata) {
        if (entry.key == key) {
            return &entry.value;
        }
    }
    return nullptr;
}

std::optional<uint64_t> meta_u64(const ProbeResult & probe,
                                const std::string & key) {
    const GgufValue * v = find_meta(probe, key);
    uint64_t out = 0;
    if (v != nullptr && v->as_u64(&out)) {
        return out;
    }
    return std::nullopt;
}

std::optional<double> meta_f64(const ProbeResult & probe,
                              const std::string & key) {
    const GgufValue * v = find_meta(probe, key);
    double out = 0.0;
    if (v != nullptr && v->as_f64(&out)) {
        return out;
    }
    return std::nullopt;
}

// A complete numeric array (the probe keeps only a bounded stored prefix).
std::optional<std::vector<uint64_t>> complete_array_u64(
        const ProbeResult & probe, const std::string & key) {
    const GgufValue * v = find_meta(probe, key);
    if (v == nullptr || v->type != GgufType::Array ||
        v->array_count != v->array_values.size()) {
        return std::nullopt;
    }
    std::vector<uint64_t> out;
    out.reserve(v->array_values.size());
    for (const GgufValue & e : v->array_values) {
        uint64_t x = 0;
        if (!e.as_u64(&x)) {
            return std::nullopt;
        }
        out.push_back(x);
    }
    return out;
}

// Turns a string / bool-or-int array / scalar into a normalized pattern string
// ("T"/"F" for arrays). *complete is false when the stored prefix is short.
std::optional<std::string> meta_pattern(const ProbeResult & probe,
                                       const std::string & key,
                                       bool * complete) {
    *complete = true;
    const GgufValue * v = find_meta(probe, key);
    if (v == nullptr) {
        return std::nullopt;
    }
    if (v->type == GgufType::String) {
        return v->string_value;
    }
    if (v->type == GgufType::Array) {
        if (v->array_count != v->array_values.size()) {
            *complete = false;
            return std::nullopt;
        }
        std::string out;
        for (const GgufValue & e : v->array_values) {
            bool b = false;
            uint64_t u = 0;
            if (e.as_bool(&b)) {
                out.push_back(b ? 'T' : 'F');
            } else if (e.as_u64(&u)) {
                out.push_back(u != 0 ? 'T' : 'F');
            } else {
                *complete = false;
                return std::nullopt;
            }
        }
        return out;
    }
    uint64_t u = 0;
    if (v->as_u64(&u)) {
        return std::to_string(u);
    }
    return std::nullopt;
}

std::optional<uint32_t> to_u32(const std::optional<uint64_t> & v) {
    if (!v.has_value() || *v > 0xffffffffULL) {
        return std::nullopt;
    }
    return static_cast<uint32_t>(*v);
}

std::string head_kv_json(const CapabilityDescriptor & d) {
    if (d.head_count_kv.has_value()) {
        return ju64(*d.head_count_kv);
    }
    if (d.head_count_kv_per_layer.has_value()) {
        const std::vector<uint64_t> & v = *d.head_count_kv_per_layer;
        std::set<uint64_t> distinct(v.begin(), v.end());
        uint64_t mn = v.empty() ? 0 : v[0];
        uint64_t mx = v.empty() ? 0 : v[0];
        for (const uint64_t x : v) {
            mn = std::min(mn, x);
            mx = std::max(mx, x);
        }
        std::vector<std::string> ds;
        for (const uint64_t x : distinct) {
            ds.push_back(ju64(x));
        }
        JObject o;
        o.add("form", jstr("per-layer"));
        o.add("layers", ju64(v.size()));
        o.add("min", ju64(mn));
        o.add("max", ju64(mx));
        o.add("distinct", jarr(ds));
        return o.str();
    }
    return jstr("NODATA:missing");
}

// ---------------------------------------------------------------------------
// RawMetadata composition from an observed probe
// ---------------------------------------------------------------------------

cyber_llama::catalog::RawMetadata raw_from_probe(const ProbeResult & probe) {
    using cyber_llama::catalog::RawMetadata;
    RawMetadata m;
    const CapabilityDescriptor & d = probe.descriptor;
    if (d.architecture.has_value()) {
        m.architecture = *d.architecture;
    }
    if (d.file_type.has_value() && *d.file_type <= 0x7fffffffULL) {
        m.file_type = static_cast<int32_t>(*d.file_type);
    }
    if (d.quantization.has_value()) {
        m.quantization = *d.quantization;
    }
    m.n_layer = to_u32(d.block_count);
    m.n_embd = to_u32(d.embedding_length);
    m.n_head = to_u32(d.head_count);
    m.n_head_kv = to_u32(d.head_count_kv);
    m.head_dim_k = to_u32(d.head_dim_k);
    m.head_dim_v = to_u32(d.head_dim_v);
    m.n_ctx = to_u32(d.context_length);
    m.n_vocab = to_u32(d.vocab_size);
    m.rope_dim = to_u32(d.rope_dimension_count);
    if (d.rope_freq_base.has_value()) {
        m.rope_freq_base = *d.rope_freq_base;
    }
    if (d.rope_scaling_type.has_value()) {
        m.rope_scaling = *d.rope_scaling_type;
    }
    m.swa_window = to_u32(d.sliding_window);
    m.expert_count = to_u32(d.expert_count);
    m.expert_used_count = to_u32(d.expert_used_count);
    m.ssm_conv_kernel = to_u32(d.ssm_conv_kernel);
    m.ssm_group_count = to_u32(d.ssm_group_count);
    m.ssm_inner_size = to_u32(d.ssm_inner_size);
    m.ssm_state_size = to_u32(d.ssm_state_size);
    m.ssm_dt_rank = to_u32(d.ssm_dt_rank);

    const std::string arch = d.architecture.value_or("");
    if (!arch.empty()) {
        const std::string p = arch + ".";
        if (const auto v = complete_array_u64(probe, p + "attention.head_count_kv")) {
            std::vector<uint32_t> per_layer;
            bool fits = true;
            for (const uint64_t x : *v) {
                if (x > 0xffffffffULL) {
                    fits = false;
                    break;
                }
                per_layer.push_back(static_cast<uint32_t>(x));
            }
            if (fits) {
                m.n_head_kv_per_layer = std::move(per_layer);
            }
        }
        if (const auto x = meta_u64(probe, p + "attention.shared_kv_layers")) {
            m.shared_kv_layers = to_u32(x);
        }
        if (const auto x = meta_u64(probe, p + "full_attention_interval")) {
            m.full_attention_interval = to_u32(x);
        }
        if (const auto x = meta_u64(probe, p + "shortconv.l_cache")) {
            m.shortconv_l_cache = to_u32(x);
        }
        if (const auto x = meta_u64(probe, p + "embedding_length_per_layer_input")) {
            m.n_embd_per_layer = to_u32(x);
        }
        if (const auto x = meta_f64(probe, p + "final_logit_softcapping")) {
            m.final_logit_softcap = *x;
        }
        bool complete = false;
        if (const auto pattern =
                    meta_pattern(probe, p + "attention.sliding_window_pattern", &complete)) {
            if (complete) {
                m.swa_pattern = *pattern;
            }
        }
        // Only claim a rope type when the GGUF carries an M-RoPE marker; other
        // rope-type knowledge belongs to llama.cpp arch handling, not GGUF.
        if (d.rope_scaling_type.has_value() &&
            d.rope_scaling_type->find("mrope") != std::string::npos) {
            m.rope_type = arch == "qwen35" ? "imrope" : "mrope";
        }
    }
    return m;
}

// ---------------------------------------------------------------------------
// ABI surface derivation: header contract vs loaded binary exports
// ---------------------------------------------------------------------------

// The header is the declared contract; the loaded shared object is the
// observed implementation. Neither side contributes a hardcoded symbol count:
// declared names are parsed from the header, exported names from the ELF
// dynamic symbol table, resolved names via dlsym, and versions from the
// header's own version annotations, the ext source, and the runtime
// cyber_llama_ext_abi_version() call.

struct AbiCheck {
    // Availability and identity.
    bool header_available = false;
    bool source_available = false;
    bool binary_available = false;
    bool header_stable = true;
    bool source_stable = true;
    bool binary_stable = true;
    std::string header_path = kDefaultAbiHeaderRel;
    std::string source_path = kDefaultAbiSourceRel;
    std::string binary_path = kDefaultAbiBinaryRel;
    std::string binary_resolved;
    uint64_t header_bytes = 0;
    uint64_t source_bytes = 0;
    uint64_t binary_size = 0;
    std::string header_sha256;
    std::string source_sha256;
    std::string binary_sha256;

    // Versions.
    int32_t binary_abi_version = -1;
    int32_t header_abi_version = -1;
    int32_t header_doc_version = 0;
    int32_t header_max_tag_version = 0;
    int32_t source_abi_version = 0;
    std::string header_version_source = "NODATA:unknown";
    bool version_sources_agree = true;

    // Symbol sets (sorted unique).
    std::vector<std::string> declared;
    std::vector<std::string> exported;
    std::vector<std::string> resolved;
    std::vector<std::string> missing;    // declared - exported
    std::vector<std::string> undeclared; // exported - declared
    std::vector<std::string> unresolved; // declared - resolved
    std::vector<std::string> additive;   // declared - exported (newer header)
    std::map<int32_t, uint32_t> version_histogram;
    std::map<std::string, int32_t> symbol_version;

    // Legacy-baseline classification (the loaded binary's version is the
    // baseline; nothing about "v7" or "32" is assumed).
    bool classification_available = false;
    bool header_tags_monotonic = true;
    uint32_t inferred_legacy_symbols = 0;
    bool legacy_matches_binary = false;
    std::string classification_reason = "NODATA:not-evaluated";

    // Verdict.
    bool version_ok = false;
    bool symbols_ok = false;
    bool resolution_ok = false;
    bool surface_ok = false;
    std::vector<std::string> blocking;
    std::string status = "NODATA:not-evaluated";
    std::string reason = "NODATA:not-evaluated";
};

std::vector<std::string> sorted_unique(std::vector<std::string> v) {
    std::sort(v.begin(), v.end());
    v.erase(std::unique(v.begin(), v.end()), v.end());
    return v;
}

std::string surface_sha256(const std::vector<std::string> & names) {
    std::string joined;
    joined.reserve(names.size() * 40);
    for (const std::string & n : names) {
        joined += n;
        joined.push_back('\n');
    }
    return cyber_llama::model_provenance::sha256_hex(joined);
}

// Extracts a `vN:` or `ABI vN` version tag from a comment line. Plain
// "v1..v7" ranges, CKV1/CKV2 codec versions and prose like "v8 adds" do not
// match; only an explicit colon tag or an "ABI vN" phrase does.
std::optional<int32_t> version_tag_in(const std::string & line) {
    for (size_t i = 0; i + 2 < line.size(); ++i) {
        const char c = line[i];
        if (c != 'v' && c != 'V') {
            continue;
        }
        if (i > 0 && std::isalnum(static_cast<unsigned char>(line[i - 1])) != 0) {
            continue; // CKV1, v1 inside an identifier
        }
        size_t j = i + 1;
        int32_t value = 0;
        size_t digits = 0;
        while (j < line.size() && line[j] >= '0' && line[j] <= '9') {
            value = value * 10 + (line[j] - '0');
            ++j;
            ++digits;
        }
        if (digits == 0 || value <= 0 || value > 999) {
            continue;
        }
        const bool abi_prefix = i >= 4 && line.compare(i - 4, 4, "ABI ") == 0;
        const bool colon_tag = j < line.size() && line[j] == ':';
        if (abi_prefix || colon_tag) {
            return value;
        }
    }
    return std::nullopt;
}

struct AbiDeclaration {
    std::string name;
    int32_t version = 1; // inferred from the nearest preceding version tag
};

struct AbiHeaderParse {
    bool ok = false;
    std::vector<AbiDeclaration> declarations;
    int32_t version_from_doc = 0;
    int32_t version_from_tags = 0;
    bool tags_monotonic = true;
    std::string reason = "NODATA:not-evaluated";
};

// Parses the ext header declarations and the version metadata the header
// itself carries. Declarations are deduplicated by name.
AbiHeaderParse parse_abi_header(const std::string & header_text) {
    AbiHeaderParse out;
    std::istringstream ss(header_text);
    std::string line;
    int32_t current_tag = 0;
    int32_t last_tag = 0;
    std::vector<std::string> doc_block;
    std::map<std::string, AbiDeclaration> by_name;
    while (std::getline(ss, line)) {
        const std::string t = trim_ascii(line);
        const bool comment = starts_with(t, "/*") || starts_with(t, "*") ||
                             starts_with(t, "//");
        if (comment) {
            doc_block.push_back(t);
            if (doc_block.size() > 24) {
                doc_block.erase(doc_block.begin());
            }
            const std::optional<int32_t> tag = version_tag_in(t);
            if (tag.has_value()) {
                if (*tag < last_tag) {
                    out.tags_monotonic = false;
                }
                last_tag = *tag;
                current_tag = *tag;
                out.version_from_tags = std::max(out.version_from_tags, *tag);
            }
            continue;
        }
        if (t.rfind("CYBER_LLAMA_EXT_API", 0) != 0) {
            continue;
        }
        const size_t pos = t.find("cyber_llama_");
        if (pos == std::string::npos) {
            continue;
        }
        const size_t end = t.find('(', pos);
        if (end == std::string::npos) {
            continue;
        }
        const std::string name = t.substr(pos, end - pos);
        AbiDeclaration decl;
        decl.name = name;
        decl.version = current_tag == 0 ? 1 : current_tag;
        if (name == "cyber_llama_ext_abi_version") {
            // The doc block directly above the version function states the
            // contract version, e.g. "extension surface (8)".
            for (const std::string & doc_line : doc_block) {
                const size_t marker = doc_line.find("ABI version");
                if (marker == std::string::npos) {
                    continue;
                }
                const size_t open = doc_line.find('(', marker);
                if (open == std::string::npos) {
                    continue;
                }
                int32_t value = 0;
                size_t digits = 0;
                for (size_t i = open + 1; i < doc_line.size() &&
                                           doc_line[i] >= '0' && doc_line[i] <= '9';
                     ++i) {
                    value = value * 10 + (doc_line[i] - '0');
                    ++digits;
                }
                if (digits != 0) {
                    out.version_from_doc = value;
                }
            }
        }
        by_name.emplace(name, decl);
    }
    for (const auto & entry : by_name) {
        out.declarations.push_back(entry.second);
    }
    out.ok = !out.declarations.empty();
    out.reason = out.ok ? "OK" : "NODATA:abi-header-no-declarations";
    return out;
}

// Reads the ABI version returned by the ext source, if the definition is
// present in the text. Used only as a cross-check of the header contract.
int32_t parse_source_abi_version(const std::string & source_text) {
    const size_t def = source_text.find("cyber_llama_ext_abi_version(void)");
    if (def == std::string::npos) {
        return 0;
    }
    const size_t brace = source_text.find('{', def);
    if (brace == std::string::npos) {
        return 0;
    }
    const size_t ret = source_text.find("return", brace);
    if (ret == std::string::npos || ret - brace > 400) {
        return 0;
    }
    size_t i = ret + 6;
    while (i < source_text.size() && (source_text[i] == ' ' || source_text[i] == '\t')) {
        ++i;
    }
    int32_t value = 0;
    size_t digits = 0;
    while (i < source_text.size() && source_text[i] >= '0' && source_text[i] <= '9') {
        value = value * 10 + (source_text[i] - '0');
        ++i;
        ++digits;
    }
    return digits == 0 ? 0 : value;
}

bool read_file_bytes(const std::string & path, std::vector<uint8_t> * out) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in) {
        return false;
    }
    const std::streamoff end = in.tellg();
    if (end < 0 || static_cast<uint64_t>(end) > kAbiBinaryHardCap) {
        return false;
    }
    in.seekg(0, std::ios::beg);
    out->assign(static_cast<size_t>(end), 0);
    if (end > 0) {
        in.read(reinterpret_cast<char *>(out->data()), end);
    }
    return static_cast<bool>(in) || in.eof();
}

// Bounds-checked little-endian ELF64 readers.
bool rd_u16(const std::vector<uint8_t> & d, uint64_t off, uint16_t * out) {
    if (off + 2 > d.size()) {
        return false;
    }
    *out = static_cast<uint16_t>(d[off] | (d[off + 1] << 8));
    return true;
}

bool rd_u32(const std::vector<uint8_t> & d, uint64_t off, uint32_t * out) {
    if (off + 4 > d.size()) {
        return false;
    }
    *out = static_cast<uint32_t>(d[off]) | (static_cast<uint32_t>(d[off + 1]) << 8) |
           (static_cast<uint32_t>(d[off + 2]) << 16) |
           (static_cast<uint32_t>(d[off + 3]) << 24);
    return true;
}

bool rd_u64(const std::vector<uint8_t> & d, uint64_t off, uint64_t * out) {
    uint32_t lo = 0;
    uint32_t hi = 0;
    if (!rd_u32(d, off, &lo) || !rd_u32(d, off + 4, &hi)) {
        return false;
    }
    *out = static_cast<uint64_t>(lo) | (static_cast<uint64_t>(hi) << 32);
    return true;
}

struct ElfExportScan {
    bool ok = false;
    std::string reason = "NODATA:not-evaluated";
    std::vector<std::string> exports;
};

// Collects defined global/weak `cyber_llama_*` names from the ELF64 dynamic
// symbol table. This observes what the shared object actually exports,
// independent of what the header declares or of dlsym.
ElfExportScan scan_elf_cyber_exports(const std::vector<uint8_t> & data) {
    ElfExportScan out;
    if (data.size() < 64 || data[0] != 0x7f || data[1] != 'E' || data[2] != 'L' ||
        data[3] != 'F') {
        out.reason = "NODATA:abi-binary-not-elf";
        return out;
    }
    if (data[4] != 2 || data[5] != 1) {
        out.reason = "NODATA:abi-elf-not-elf64-le";
        return out;
    }
    uint64_t shoff = 0;
    uint16_t shentsize = 0;
    uint16_t shnum = 0;
    if (!rd_u64(data, 0x28, &shoff) || !rd_u16(data, 0x3a, &shentsize) ||
        !rd_u16(data, 0x3c, &shnum) || shentsize < 64 || shnum == 0) {
        out.reason = "NODATA:abi-elf-header-malformed";
        return out;
    }
    bool found = false;
    uint64_t dyn_off = 0;
    uint64_t dyn_size = 0;
    uint64_t dyn_entsize = 0;
    uint32_t dyn_link = 0;
    for (uint16_t i = 0; i < shnum; ++i) {
        const uint64_t base = shoff + static_cast<uint64_t>(i) * shentsize;
        uint32_t type = 0;
        if (!rd_u32(data, base + 4, &type)) {
            break;
        }
        if (type != 11 /* SHT_DYNSYM */) {
            continue;
        }
        if (!rd_u64(data, base + 0x18, &dyn_off) ||
            !rd_u64(data, base + 0x20, &dyn_size) ||
            !rd_u32(data, base + 0x28, &dyn_link) ||
            !rd_u64(data, base + 0x38, &dyn_entsize)) {
            break;
        }
        found = true;
        break;
    }
    if (!found || dyn_entsize < 24) {
        out.reason = "NODATA:abi-dynsym-unavailable";
        return out;
    }
    const uint64_t str_base = shoff + static_cast<uint64_t>(dyn_link) * shentsize;
    uint64_t str_off = 0;
    uint64_t str_size = 0;
    if (!rd_u64(data, str_base + 0x18, &str_off) ||
        !rd_u64(data, str_base + 0x20, &str_size) ||
        str_off + str_size > data.size() || dyn_off + dyn_size > data.size()) {
        out.reason = "NODATA:abi-dynsym-malformed";
        return out;
    }
    for (uint64_t off = dyn_off; off + 24 <= dyn_off + dyn_size; off += dyn_entsize) {
        uint32_t name_off = 0;
        uint16_t shndx = 0;
        if (!rd_u32(data, off, &name_off) || !rd_u16(data, off + 6, &shndx)) {
            break;
        }
        if (shndx == 0 /* SHN_UNDEF */) {
            continue;
        }
        const uint8_t bind = data[off + 4] >> 4;
        if (bind != 1 && bind != 2) { // STB_GLOBAL, STB_WEAK
            continue;
        }
        if (name_off >= str_size) {
            continue;
        }
        std::string name;
        for (uint64_t p = str_off + name_off; p < str_off + str_size && data[p] != 0;
             ++p) {
            name.push_back(static_cast<char>(data[p]));
        }
        if (starts_with(name, "cyber_llama_")) {
            out.exports.push_back(std::move(name));
        }
    }
    out.exports = sorted_unique(std::move(out.exports));
    out.ok = true;
    out.reason = out.exports.empty() ? "NODATA:abi-no-cyber-exports" : "OK";
    return out;
}

struct AbiClassification {
    std::vector<std::string> missing;
    std::vector<std::string> undeclared;
    std::vector<std::string> unresolved;
    std::vector<std::string> additive;
    bool version_ok = false;
    bool symbols_ok = false;
    bool resolution_ok = false;
    bool surface_ok = false;
};

std::vector<std::string> set_difference(const std::vector<std::string> & a,
                                       const std::vector<std::string> & b) {
    std::vector<std::string> out;
    for (const std::string & x : a) {
        if (!std::binary_search(b.begin(), b.end(), x)) {
            out.push_back(x);
        }
    }
    return out;
}

// Pure set logic shared by the audit and the self-test. All inputs are sorted
// unique.
AbiClassification classify_abi(const std::vector<std::string> & declared,
                               const std::vector<std::string> & exported,
                               const std::vector<std::string> & resolved,
                               int32_t header_version, int32_t binary_version) {
    AbiClassification c;
    c.missing = set_difference(declared, exported);
    c.undeclared = set_difference(exported, declared);
    c.unresolved = set_difference(declared, resolved);
    c.additive = c.missing;
    c.version_ok = header_version > 0 && binary_version > 0 &&
                   header_version == binary_version;
    c.symbols_ok = c.missing.empty() && c.undeclared.empty();
    c.resolution_ok = c.unresolved.empty() && resolved.size() == declared.size();
    c.surface_ok = c.symbols_ok && c.resolution_ok;
    return c;
}

AbiCheck run_abi_check(const std::string & repo_root, const std::string & header_rel,
                       const std::string & source_rel, const std::string & binary_rel) {
    AbiCheck out;
    out.header_path = header_rel;
    out.source_path = source_rel;
    out.binary_path = binary_rel;
    if (repo_root.empty()) {
        out.status = "NODATA:repo-root-missing";
        out.reason = "NODATA:repo-root-missing";
        return out;
    }

    // Header contract: read once, hash and parse the same bytes.
    const std::string header_path = resolve_path(repo_root, header_rel);
    std::string header_text;
    if (!read_file_text(header_path, &header_text)) {
        out.status = "NODATA:abi-header-unavailable";
        out.reason = "NODATA:abi-header-unavailable";
        return out;
    }
    out.header_available = true;
    out.header_bytes = header_text.size();
    out.header_sha256 = cyber_llama::model_provenance::sha256_hex(header_text);
    const AbiHeaderParse hp = parse_abi_header(header_text);
    for (const AbiDeclaration & d : hp.declarations) {
        out.declared.push_back(d.name);
        out.symbol_version[d.name] = d.version;
        ++out.version_histogram[d.version];
    }
    out.declared = sorted_unique(std::move(out.declared));
    out.header_doc_version = hp.version_from_doc;
    out.header_max_tag_version = hp.version_from_tags;
    out.header_tags_monotonic = hp.tags_monotonic;

    // Ext source: version cross-check only; it is never required.
    const std::string source_path = resolve_path(repo_root, source_rel);
    std::string source_text;
    if (read_file_text(source_path, &source_text)) {
        out.source_available = true;
        out.source_bytes = source_text.size();
        out.source_sha256 = cyber_llama::model_provenance::sha256_hex(source_text);
        out.source_abi_version = parse_source_abi_version(source_text);
    }

    if (hp.version_from_doc > 0) {
        out.header_abi_version = hp.version_from_doc;
        out.header_version_source = "abi-version-doc-comment";
    } else if (hp.version_from_tags > 0) {
        out.header_abi_version = hp.version_from_tags;
        out.header_version_source = "max-header-version-tag";
    } else if (out.source_abi_version > 0) {
        out.header_abi_version = out.source_abi_version;
        out.header_version_source = "ext-source-return";
    } else {
        out.header_version_source = "NODATA:unresolved";
    }
    out.version_sources_agree =
            (hp.version_from_doc == 0 || out.source_abi_version == 0 ||
             hp.version_from_doc == out.source_abi_version) &&
            (hp.version_from_doc == 0 || hp.version_from_tags == 0 ||
             hp.version_from_doc == hp.version_from_tags);

    // Binary: read once for the ELF export table + hash.
    const std::string binary = resolve_path(repo_root, binary_rel);
    std::vector<uint8_t> binary_bytes;
    if (!read_file_bytes(binary, &binary_bytes)) {
        out.status = "NODATA:abi-binary-unavailable";
        out.reason = "NODATA:abi-binary-unavailable";
        return out;
    }
    out.binary_available = true;
    out.binary_size = binary_bytes.size();
    out.binary_sha256 = cyber_llama::model_provenance::sha256_hex(
            std::string_view(reinterpret_cast<const char *>(binary_bytes.data()),
                             binary_bytes.size()));
    {
        char resolved[PATH_MAX];
        if (::realpath(binary.c_str(), resolved) != nullptr) {
            out.binary_resolved = resolved;
        }
    }
    const ElfExportScan elf = scan_elf_cyber_exports(binary_bytes);
    out.exported = elf.exports;

    // Runtime view: the version the library reports and dlsym resolution.
    void * handle = ::dlopen(binary.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (handle == nullptr) {
        handle = ::dlopen(binary.c_str(), RTLD_LAZY | RTLD_LOCAL);
    }
    if (handle == nullptr) {
        const char * err = ::dlerror();
        out.status = "NODATA:abi-dlopen-failed";
        out.reason = "NODATA:abi-dlopen-failed:" +
                     truncate_text(err != nullptr ? err : "unknown", 200);
        return out;
    }
    using AbiVersionFn = int32_t (*)();
    AbiVersionFn fn = reinterpret_cast<AbiVersionFn>(
            ::dlsym(handle, "cyber_llama_ext_abi_version"));
    if (fn != nullptr) {
        out.binary_abi_version = fn();
    }
    for (const std::string & name : out.declared) {
        if (::dlsym(handle, name.c_str()) != nullptr) {
            out.resolved.push_back(name);
        }
    }
    ::dlclose(handle);
    out.resolved = sorted_unique(std::move(out.resolved));

    // Stability: the files must not have changed while the audit ran.
    {
        std::string again;
        out.header_stable = read_file_text(header_path, &again) &&
                            cyber_llama::model_provenance::sha256_hex(again) ==
                                    out.header_sha256;
    }
    if (out.source_available) {
        std::string again;
        out.source_stable = read_file_text(source_path, &again) &&
                            cyber_llama::model_provenance::sha256_hex(again) ==
                                    out.source_sha256;
    }
    {
        std::string again;
        out.binary_stable = read_file_text(binary, &again) &&
                            cyber_llama::model_provenance::sha256_hex(again) ==
                                    out.binary_sha256;
    }

    const AbiClassification c = classify_abi(
            out.declared, out.exported, out.resolved, out.header_abi_version,
            out.binary_abi_version);
    out.missing = c.missing;
    out.undeclared = c.undeclared;
    out.unresolved = c.unresolved;
    out.additive = c.additive;
    out.version_ok = c.version_ok;
    out.symbols_ok = c.symbols_ok;
    out.resolution_ok = c.resolution_ok;
    out.surface_ok = c.surface_ok;

    // Legacy-baseline classification: the binary's reported version is the
    // baseline, and every header symbol tagged at or below it is expected to
    // be exported. No particular baseline number is assumed.
    out.classification_available = hp.tags_monotonic &&
                                   out.header_abi_version > 0 &&
                                   out.binary_abi_version > 0;
    if (out.classification_available) {
        std::vector<std::string> inferred_legacy;
        for (const AbiDeclaration & d : hp.declarations) {
            if (d.version <= out.binary_abi_version) {
                inferred_legacy.push_back(d.name);
            }
        }
        inferred_legacy = sorted_unique(std::move(inferred_legacy));
        out.inferred_legacy_symbols =
                static_cast<uint32_t>(inferred_legacy.size());
        out.legacy_matches_binary = inferred_legacy == out.exported;
        out.classification_reason = out.legacy_matches_binary
                                            ? "OK"
                                            : "RED:abi-legacy-baseline-mismatch";
    } else {
        out.classification_reason = !hp.tags_monotonic
                                            ? "NODATA:abi-version-tags-non-monotonic"
                                            : "NODATA:abi-version-unresolved";
    }

    if (!out.version_sources_agree) {
        out.status = "RED:abi-version-source-drift";
    } else if (!out.header_stable) {
        out.status = "RED:abi-header-changed-during-audit";
    } else if (!out.source_stable) {
        out.status = "RED:abi-source-changed-during-audit";
    } else if (!out.binary_stable) {
        out.status = "RED:abi-binary-changed-during-audit";
    } else if (!elf.ok) {
        out.status = elf.reason;
    } else if (out.binary_abi_version < 0) {
        out.status = "NODATA:abi-binary-version-unresolved";
    } else if (out.header_abi_version < 0) {
        out.status = "NODATA:abi-header-version-unresolved";
    } else if (!out.version_ok) {
        out.status = "RED:abi-version-mismatch";
    } else if (!out.missing.empty()) {
        out.status = "RED:abi-missing-symbols";
    } else if (!out.undeclared.empty()) {
        out.status = "RED:abi-undeclared-exports";
    } else if (!out.unresolved.empty()) {
        out.status = "RED:abi-unresolved-symbols";
    } else if (!out.resolution_ok) {
        out.status = "RED:abi-resolution-inconsistent";
    } else if (out.classification_available && !out.legacy_matches_binary) {
        out.status = "RED:abi-legacy-baseline-mismatch";
    } else if (!out.classification_available) {
        out.status = "NODATA:abi-version-classification-unavailable";
    } else {
        out.status = "OK";
    }
    out.reason = out.status;

    // Every failing axis is recorded, not only the headline status.
    out.blocking.push_back(out.status);
    if (!out.missing.empty()) {
        out.blocking.push_back("RED:abi-missing-symbols");
    }
    if (!out.undeclared.empty()) {
        out.blocking.push_back("RED:abi-undeclared-exports");
    }
    if (!out.unresolved.empty()) {
        out.blocking.push_back("RED:abi-unresolved-symbols");
    }
    if (out.classification_available && !out.legacy_matches_binary) {
        out.blocking.push_back("RED:abi-legacy-baseline-mismatch");
    }
    out.blocking = sorted_unique(std::move(out.blocking));
    return out;
}

std::string jstr_array(const std::vector<std::string> & v) {
    std::vector<std::string> items;
    items.reserve(v.size());
    for (const std::string & s : v) {
        items.push_back(jstr(s));
    }
    return jarr(items);
}

std::string version_histogram_json(const std::map<int32_t, uint32_t> & hist) {
    JObject o;
    for (const auto & entry : hist) {
        o.add(std::to_string(entry.first), ju64(entry.second));
    }
    return o.str();
}

std::string abi_json(const AbiCheck & abi) {
    JObject o;
    o.add("status", jstr(abi.status));
    o.add("reason", jstr(abi.reason));
    o.add("blocking_reasons", jstr_array(abi.blocking));
    o.add("header", jstr(abi.header_path));
    o.add("header_available", jbool(abi.header_available));
    o.add("header_stable", jbool(abi.header_stable));
    o.add("header_sha256", abi.header_available ? jstr(abi.header_sha256)
                                               : jstr("NODATA:missing"));
    o.add("header_bytes", abi.header_available ? ju64(abi.header_bytes)
                                              : jstr("NODATA:missing"));
    o.add("source", jstr(abi.source_path));
    o.add("source_available", jbool(abi.source_available));
    o.add("source_stable", jbool(abi.source_stable));
    o.add("source_sha256", abi.source_available ? jstr(abi.source_sha256)
                                               : jstr("NODATA:missing"));
    o.add("source_bytes", abi.source_available ? ju64(abi.source_bytes)
                                              : jstr("NODATA:missing"));
    o.add("binary", jstr(abi.binary_path));
    o.add("binary_resolved", abi.binary_resolved.empty() ? jstr("NODATA:missing")
                                                        : jstr(abi.binary_resolved));
    o.add("binary_available", jbool(abi.binary_available));
    o.add("binary_stable", jbool(abi.binary_stable));
    o.add("binary_sha256", abi.binary_available ? jstr(abi.binary_sha256)
                                               : jstr("NODATA:missing"));
    o.add("binary_size_bytes", abi.binary_available ? ju64(abi.binary_size)
                                                   : jstr("NODATA:missing"));
    o.add("binary_abi_version", abi.binary_abi_version >= 0
                                        ? ji64(abi.binary_abi_version)
                                        : jstr("NODATA:unresolved"));
    o.add("header_abi_version", abi.header_abi_version > 0
                                        ? ji64(abi.header_abi_version)
                                        : jstr("NODATA:unresolved"));
    o.add("header_version_source", jstr(abi.header_version_source));
    JObject ev;
    ev.add("doc_comment", abi.header_doc_version > 0 ? ji64(abi.header_doc_version)
                                                     : jstr("NODATA:missing"));
    ev.add("max_version_tag", abi.header_max_tag_version > 0
                                      ? ji64(abi.header_max_tag_version)
                                      : jstr("NODATA:missing"));
    ev.add("source_return", abi.source_abi_version > 0
                                    ? ji64(abi.source_abi_version)
                                    : jstr("NODATA:missing"));
    ev.add("sources_agree", jbool(abi.version_sources_agree));
    o.add("version_evidence", ev.str());
    o.add("declared_symbols", abi.header_available ? ju64(abi.declared.size())
                                                   : jstr("NODATA:missing"));
    o.add("exported_symbols", abi.binary_available ? ju64(abi.exported.size())
                                                  : jstr("NODATA:missing"));
    o.add("resolved_symbols", abi.binary_available ? ju64(abi.resolved.size())
                                                  : jstr("NODATA:missing"));
    o.add("legacy_baseline_symbols", abi.binary_available ? ju64(abi.exported.size())
                                                         : jstr("NODATA:missing"));
    o.add("additive_symbols", ju64(abi.additive.size()));
    o.add("additive_symbol_names", jstr_array(abi.additive));
    o.add("missing_symbols", ju64(abi.missing.size()));
    o.add("missing_symbol_names", jstr_array(abi.missing));
    o.add("undeclared_export_symbols", ju64(abi.undeclared.size()));
    o.add("undeclared_export_names", jstr_array(abi.undeclared));
    o.add("unresolved_symbols", ju64(abi.unresolved.size()));
    o.add("unresolved_symbol_names", jstr_array(abi.unresolved));
    o.add("declared_surface_sha256",
          abi.header_available ? jstr(surface_sha256(abi.declared))
                               : jstr("NODATA:missing"));
    o.add("exported_surface_sha256",
          abi.binary_available ? jstr(surface_sha256(abi.exported))
                               : jstr("NODATA:missing"));
    o.add("resolved_surface_sha256",
          abi.binary_available ? jstr(surface_sha256(abi.resolved))
                               : jstr("NODATA:missing"));
    o.add("version_histogram", abi.header_available
                                       ? version_histogram_json(abi.version_histogram)
                                       : jstr("NODATA:missing"));

    JObject legacy;
    legacy.add("source", jstr("loaded-binary-exports"));
    legacy.add("abi_version", abi.binary_abi_version >= 0
                                      ? ji64(abi.binary_abi_version)
                                      : jstr("NODATA:unresolved"));
    legacy.add("symbols", abi.binary_available ? ju64(abi.exported.size())
                                              : jstr("NODATA:missing"));
    legacy.add("surface_sha256", abi.binary_available
                                         ? jstr(surface_sha256(abi.exported))
                                         : jstr("NODATA:missing"));
    legacy.add("is_legacy_of_header",
               jbool(abi.binary_abi_version > 0 && abi.header_abi_version > 0 &&
                     abi.binary_abi_version < abi.header_abi_version));
    o.add("legacy_baseline", legacy.str());

    JObject cls;
    cls.add("status", jstr(abi.classification_reason));
    cls.add("available", jbool(abi.classification_available));
    cls.add("header_tags_monotonic", jbool(abi.header_tags_monotonic));
    cls.add("inferred_legacy_symbols",
            abi.classification_available ? ju64(abi.inferred_legacy_symbols)
                                         : jstr("NODATA:missing"));
    cls.add("binary_exported_symbols", abi.binary_available
                                              ? ju64(abi.exported.size())
                                              : jstr("NODATA:missing"));
    cls.add("legacy_matches_binary",
            abi.classification_available ? jbool(abi.legacy_matches_binary)
                                         : jstr("NODATA:missing"));
    o.add("version_classification", cls.str());

    o.add("version_ok", jbool(abi.version_ok));
    o.add("symbols_ok", jbool(abi.symbols_ok));
    o.add("resolution_ok", jbool(abi.resolution_ok));
    o.add("surface_ok", jbool(abi.surface_ok));
    return o.str();
}

// ---------------------------------------------------------------------------
// Per-model audit row
// ---------------------------------------------------------------------------

struct ModelAudit {
    std::string key;
    std::string display;
    std::string rel_path;
    std::string path;
    bool exists = false;
    std::string label = "NODATA:not-evaluated";

    HashScope scope = HashScope::None;
    uint64_t file_size = 0;
    FileHash hash;

    ProbeResult probe;
    bool probe_ok = false;

    cyber_llama::gguf_vocab::ExtractResult vocab_extract;
    cyber_llama::gguf_vocab::AdapterResult vocab_adapter;
    cyber_llama::gguf_vocab::AdapterResult vocab_from_probe;

    cyber_llama::catalog::Resolution resolution;
    std::string builtin_descriptor_sha;
    std::string builtin_recorded_sha;
    uint64_t builtin_recorded_size = 0;
    bool descriptor_matches_builtin = false;
    bool sha_matches_builtin = false;
    bool size_matches_builtin = false;

    cyber_llama::dynarch::ArchProbeResult dyn;
    cyber_llama::dynarch::CapabilityNegotiation negotiation;

    cyber_llama::onboarding::OnboardReceipt onboard;
    bool onboard_verified = false;
    std::string onboard_verify_reason = "NODATA:not-evaluated";

    cyber_llama::fleet::ModelConformance conf;

    std::vector<std::string> nodata;

    void note(const char * stage, const std::string & value) {
        if (starts_with(value, "NODATA:") || starts_with(value, "RED:")) {
            nodata.push_back(std::string(stage) + ":" + value);
        }
    }
};

std::string vocab_kind_to_tokenizer_type(cyber_llama::gguf_vocab::VocabKind kind) {
    using cyber_llama::gguf_vocab::VocabKind;
    switch (kind) {
        case VocabKind::Bpe: return "bpe";
        case VocabKind::SentencePiece: return "spm";
        case VocabKind::Word: return "wordpiece";
        case VocabKind::Greedy: return "byte";
        case VocabKind::Unknown: break;
    }
    return "";
}

ModelAudit audit_one(const ModelSpec & spec, const std::string & models_root,
                     HashScope scope) {
    using namespace cyber_llama;
    ModelAudit a;
    a.key = spec.key;
    a.display = spec.display;
    a.rel_path = spec.rel_path;
    a.path = models_root + "/" + a.rel_path;

    const std::optional<uint64_t> size = file_size_bytes(a.path);
    if (!size.has_value()) {
        a.label = "NODATA:model-file-missing";
        a.nodata.push_back("file:NODATA:model-file-missing");
        a.probe.reason = "NODATA:model-file-missing";
        return a;
    }
    a.exists = true;
    a.file_size = *size;
    a.scope = scope;

    // Identity hash: streamed read-only in bounded chunks (never a model load).
    a.hash = hash_model_file(a.path, a.file_size, scope);
    a.note("hash", a.hash.reason);

    // Bounded GGUF metadata probe (header + metadata + tensor info only).
    gguf_probe::ProbeLimits plim;
    plim.max_probe_bytes = kProbeBytes;
    plim.max_metadata_bytes = kProbeBytes;
    a.probe = gguf_probe::probe_file(a.path, plim);
    a.probe_ok = a.probe.status == gguf_probe::ProbeStatus::Ok;
    a.label = a.probe_ok ? "OBSERVED" : a.probe.reason;
    a.note("probe", a.probe.reason);

    // Tokenizer metadata adapter: needs the metadata table in memory. The
    // probe's bytes_consumed ends after tensor info, so it covers the table.
    if (a.probe_ok && a.probe.bytes_consumed > 0 &&
        a.probe.bytes_consumed <= kVocabHardCap) {
        std::vector<uint8_t> buffer;
        if (read_front_bytes(a.path, a.probe.bytes_consumed, &buffer)) {
            gguf_vocab::AdapterLimits vlim;
            vlim.max_metadata_bytes =
                    std::max<uint64_t>(vlim.max_metadata_bytes, buffer.size());
            a.vocab_extract = gguf_vocab::extract_tokenizer_metadata(buffer, vlim);
            buffer.clear();
            buffer.shrink_to_fit();
            if (a.vocab_extract.ok()) {
                a.vocab_adapter = gguf_vocab::adapt_tokenizer_metadata(
                        a.vocab_extract.metadata, vlim);
            }
        } else {
            a.vocab_extract.reason = "NODATA:metadata-read-failed";
        }
        a.vocab_from_probe = gguf_vocab::adapt_probe(a.probe);
    } else if (a.probe_ok) {
        a.vocab_extract.reason = "NODATA:metadata-cap-exceeded";
    } else {
        a.vocab_extract.reason = "NODATA:probe-not-ok";
    }
    a.note("vocab-extract", a.vocab_extract.reason);
    a.note("vocab-adapter", a.vocab_adapter.reason);
    a.note("vocab-from-probe", a.vocab_from_probe.reason);

    // Catalog resolution of the observed metadata.
    const catalog::RawMetadata raw = raw_from_probe(a.probe);
    a.resolution = catalog::resolve_metadata(raw);
    a.note("catalog", a.resolution.reason);
    const catalog::ModelDescriptor * builtin =
            raw.architecture.empty() ? nullptr : catalog::lookup_builtin(raw.architecture);
    if (builtin != nullptr) {
        a.builtin_descriptor_sha = catalog::descriptor_sha256(*builtin);
        a.builtin_recorded_sha = builtin->sha256;
        a.builtin_recorded_size = builtin->file_size_bytes;
        a.descriptor_matches_builtin =
                a.resolution.status == catalog::CatalogStatus::Ok &&
                catalog::descriptor_sha256(a.resolution.descriptor) ==
                        a.builtin_descriptor_sha;
        a.sha_matches_builtin = a.hash.ok && !builtin->sha256.empty() &&
                                a.hash.sha256 == builtin->sha256;
        a.size_matches_builtin = a.file_size == builtin->file_size_bytes;
    }

    // Dynamic-architecture family probe + capability negotiation.
    const catalog::ModelDescriptor * rd =
            a.resolution.status == catalog::CatalogStatus::Ok ? &a.resolution.descriptor
                                                             : nullptr;
    const CapabilityDescriptor & pd = a.probe.descriptor;
    const uint32_t n_layers =
            rd != nullptr ? rd->n_layer : (to_u32(pd.block_count).value_or(0));
    const uint32_t n_embd =
            rd != nullptr ? rd->n_embd : (to_u32(pd.embedding_length).value_or(0));
    const uint32_t n_heads =
            rd != nullptr ? rd->n_head : (to_u32(pd.head_count).value_or(0));
    uint32_t n_kv_heads = rd != nullptr ? rd->n_head_kv : (to_u32(pd.head_count_kv).value_or(0));
    if (n_kv_heads == 0 && pd.head_count_kv_per_layer.has_value() &&
        !pd.head_count_kv_per_layer->empty()) {
        for (const uint64_t x : *pd.head_count_kv_per_layer) {
            n_kv_heads = std::max<uint32_t>(n_kv_heads, static_cast<uint32_t>(std::min<uint64_t>(x, 0xffffffffULL)));
        }
    }
    const uint32_t n_ctx =
            rd != nullptr ? rd->n_ctx : (to_u32(pd.context_length).value_or(0));
    const std::string arch = pd.architecture.value_or("");

    dynarch::ArchDescriptor ad;
    ad.name = a.key;
    ad.type_name = arch;
    ad.n_layers = n_layers;
    ad.d_model = n_embd;
    ad.n_heads = n_heads;
    ad.n_kv_heads = n_kv_heads;
    ad.context_length = n_ctx;
    ad.quantization = lower_ascii(rd != nullptr ? rd->quantization
                                               : pd.quantization.value_or("unknown"));
    ad.max_loop_hops = 1u;
    ad.hop_support = false;
    // Deliberately no loopable ranges here: this is the bare family probe
    // (the fleet's loop/hop decision is the catalog + hop_compiler path).
    a.dyn = dynarch::DynamicArchRegistry::builtin().probe(ad);
    a.note("dynamic-arch", dynarch::arch_status_reason(a.dyn.status));

    dynarch::CapabilityRequest dreq;
    dreq.required_context = std::min<uint32_t>(n_ctx, 4096u);
    dreq.required_loops = 4u;
    dreq.require_hop_support = true;
    dreq.require_kv_sharing = true;
    a.negotiation = dynarch::DynamicArchRegistry::builtin().negotiate(ad, dreq);
    a.note("dynamic-negotiate", a.negotiation.reason);

    // Model onboarding receipt (resource budget deliberately unknown).
    auto nz = [](uint32_t v) -> std::optional<uint32_t> {
        return v == 0 ? std::nullopt : std::optional<uint32_t>(v);
    };
    onboarding::ModelMetadata om;
    om.architecture = arch;
    om.n_layers = nz(n_layers);
    om.n_embd = nz(n_embd);
    om.n_heads = nz(n_heads);
    om.n_kv_heads = nz(n_kv_heads);
    om.head_dim = rd != nullptr ? nz(rd->head_dim_k) : to_u32(pd.head_dim_k);
    om.context_length = nz(n_ctx);
    om.vocab_size = rd != nullptr ? nz(rd->n_vocab) : to_u32(pd.vocab_size);
    om.file_type = rd != nullptr ? std::optional<int32_t>(rd->file_type)
                                 : std::optional<int32_t>();
    om.quantization = rd != nullptr ? rd->quantization : pd.quantization.value_or("");
    om.tokenizer_type = vocab_kind_to_tokenizer_type(a.vocab_adapter.kind);
    om.rope_dim = rd != nullptr ? nz(rd->rope_dim) : to_u32(pd.rope_dimension_count);
    if (pd.rope_freq_base.has_value() && *pd.rope_freq_base > 0.0) {
        om.rope_freq_base = pd.rope_freq_base;
    }
    om.rope_scaling = rd != nullptr ? rd->rope_scaling : "";
    // The catalog scaling string is a detailed encoding; onboarding's simple
    // field accepts only the four standard kinds. Pass the kind prefix when it
    // is standard, otherwise pass the raw tag so it stays typed NODATA.
    {
        const std::string & raw = om.rope_scaling;
        const size_t colon = raw.find(':');
        const std::string prefix = colon == std::string::npos ? raw : raw.substr(0, colon);
        if (prefix == "none" || prefix == "linear" || prefix == "yarn" ||
            prefix == "dynamic") {
            om.rope_scaling = prefix;
        }
    }
    om.sliding_window = rd != nullptr ? nz(rd->swa_window) : to_u32(pd.sliding_window);
    om.is_ssm = pd.ssm_state_size.has_value() || pd.ssm_inner_size.has_value();
    om.is_recurrent = pd.recurrent.value_or(false);
    om.is_hybrid = om.is_ssm && pd.head_count.has_value();
    om.is_moe = pd.moe.value_or(false) || pd.expert_count.has_value();
    om.n_experts = to_u32(pd.expert_count);
    om.n_experts_used = to_u32(pd.expert_used_count);
    om.ssm_state_size = to_u32(pd.ssm_state_size);
    om.ssm_conv_kernel = to_u32(pd.ssm_conv_kernel);
    om.ssm_inner_size = to_u32(pd.ssm_inner_size);
    om.ssm_group_count = to_u32(pd.ssm_group_count);
    om.loop_hint = !pd.loop_hints.empty();
    om.hop_hint = false;
    if (rd != nullptr) {
        const std::string sharing = catalog::kv_sharing_name(rd->loop_kv_sharing);
        if (sharing == "shared") {
            om.kv_sharing_hint = "shared";
        } else if (sharing == "unshared") {
            om.kv_sharing_hint = "separate";
        } else if (sharing == "layer-reused") {
            om.kv_sharing_hint = "hybrid";
        } else {
            om.kv_sharing_hint = "unknown";
        }
        for (const catalog::LayerRange & r : rd->loopable_ranges) {
            om.loop_windows.push_back(onboarding::LayerRange{r.begin, r.end});
        }
    }

    onboarding::CapabilityRequest oreq;
    oreq.required_context = std::min<uint32_t>(n_ctx, 4096u);
    oreq.requested_loops = 4u;
    oreq.requested_hops = 4u;
    const onboarding::ResourceBudget budget; // known=false: never invented
    onboarding::OnboardOptions oopt;
    oopt.require_resource_plan = true;
    oopt.allow_generic_fallback = true;
    a.onboard = onboarding::onboard_metadata(
            om, oreq, budget, onboarding::OnboardingRegistry::builtin(), oopt);
    a.onboard_verify_reason = "OK";
    a.onboard_verified = onboarding::verify_receipt(a.onboard, &a.onboard_verify_reason);
    a.note("onboarding", a.onboard.reason);

    // Fleet conformance composition (metadata-only; memory deliberately
    // unknown so no VRAM number is invented).
    const fleet::ConformanceRequest freq;
    a.conf = fleet::evaluate_metadata(raw, freq);
    a.note("fleet", a.conf.reason);
    a.note("fleet-hop", a.conf.hop_reason);
    a.note("fleet-hop-plan", a.conf.hop_plan_reason);
    a.note("fleet-rope", a.conf.rope_reason);
    a.note("fleet-context", a.conf.context_reason);
    a.note("fleet-resource", a.conf.resource_reason);
    a.note("fleet-parallel-cap", a.conf.parallel_cap_reason);
    a.note("fleet-registry", a.conf.registry_reason);
    a.note("fleet-readonly-training", a.conf.readonly.training_reason);
    a.note("fleet-readonly-calibration", a.conf.readonly.calibration_reason);
    return a;
}

// ---------------------------------------------------------------------------
// JSON rendering of one model row
// ---------------------------------------------------------------------------

std::string probe_geometry_json(const ProbeResult & probe) {
    const CapabilityDescriptor & d = probe.descriptor;
    JObject o;
    o.add("architecture", jopt_str(d.architecture));
    o.add("block_count", jopt_u64(d.block_count));
    o.add("embedding_length", jopt_u64(d.embedding_length));
    o.add("head_count", jopt_u64(d.head_count));
    o.add("head_count_kv", head_kv_json(d));
    o.add("head_dim_k", jopt_u64(d.head_dim_k));
    o.add("head_dim_v", jopt_u64(d.head_dim_v));
    o.add("context_length", jopt_u64(d.context_length));
    o.add("vocab_size", jopt_u64(d.vocab_size));
    o.add("sliding_window", jopt_u64(d.sliding_window));
    o.add("rope_dimension_count", jopt_u64(d.rope_dimension_count));
    o.add("rope_freq_base", d.rope_freq_base.has_value() ? jd(*d.rope_freq_base)
                                                        : jstr("NODATA:missing"));
    o.add("rope_freq_scale", d.rope_freq_scale.has_value() ? jd(*d.rope_freq_scale)
                                                          : jstr("NODATA:missing"));
    o.add("rope_scaling_type", jopt_str(d.rope_scaling_type));
    o.add("expert_count", jopt_u64(d.expert_count));
    o.add("expert_used_count", jopt_u64(d.expert_used_count));
    o.add("moe", jopt_bool(d.moe));
    o.add("recurrent", jopt_bool(d.recurrent));
    o.add("ssm_conv_kernel", jopt_u64(d.ssm_conv_kernel));
    o.add("ssm_group_count", jopt_u64(d.ssm_group_count));
    o.add("ssm_inner_size", jopt_u64(d.ssm_inner_size));
    o.add("ssm_state_size", jopt_u64(d.ssm_state_size));
    o.add("ssm_dt_rank", jopt_u64(d.ssm_dt_rank));
    return o.str();
}

std::string probe_flags_json(const ProbeResult & probe) {
    const CapabilityDescriptor & d = probe.descriptor;
    JObject o;
    o.add("file_type", jopt_u32(d.file_type));
    o.add("quantization", jopt_str(d.quantization));
    o.add("dominant_tensor_type", jopt_str(d.dominant_tensor_type));
    o.add("tensor_count", jopt_u64(d.tensor_count));
    o.add("metadata_kv_count", jopt_u64(d.metadata_kv_count));
    o.add("loop_hint_count", ju64(d.loop_hints.size()));
    o.add("loop_hints_truncated", jbool(d.loop_hints_truncated));
    std::vector<std::string> hist;
    for (const auto & h : d.tensor_type_histogram) {
        JObject e;
        e.add("type_code", ju64(h.first));
        e.add("count", ju64(h.second));
        hist.push_back(e.str());
    }
    o.add("tensor_type_histogram", jarr(hist));
    return o.str();
}

std::string vocab_json(const ModelAudit & a) {
    const auto & ex = a.vocab_extract;
    const auto & ad = a.vocab_adapter;
    const auto & fp = a.vocab_from_probe;
    JObject o;
    o.add("extract_status", jstr(ex.reason));
    o.add("extract_detail", ex.detail.empty() ? jstr("") : jstr(truncate_text(ex.detail, 160)));
    o.add("metadata_kv_count", ex.ok() ? ju64(ex.metadata_kv_count) : jstr("NODATA:missing"));
    o.add("tensor_count", ex.ok() ? ju64(ex.tensor_count) : jstr("NODATA:missing"));
    o.add("bytes_consumed", ex.ok() ? ju64(ex.bytes_consumed) : jstr("NODATA:missing"));
    o.add("adapter_status", jstr(ad.reason));
    o.add("adapter_detail", ad.detail.empty() ? jstr("") : jstr(truncate_text(ad.detail, 160)));
    o.add("kind", ad.ok() ? jstr(cyber_llama::gguf_vocab::vocab_kind_name(ad.kind))
                          : jstr("NODATA:missing"));
    o.add("model_type", ad.model_type.empty() ? jstr("NODATA:missing") : jstr(ad.model_type));
    o.add("token_count", ad.ok() ? ju64(ad.receipt.token_count) : jstr("NODATA:missing"));
    o.add("merge_count", ad.ok() ? ju64(ad.receipt.merge_count) : jstr("NODATA:missing"));
    o.add("byte_tokens_present",
          ad.ok() ? ju64(ad.receipt.byte_tokens_present) : jstr("NODATA:missing"));
    o.add("bpe_base_bytes_present",
          ad.ok() ? ju64(ad.receipt.bpe_base_bytes_present) : jstr("NODATA:missing"));
    o.add("has_byte_fallback", ad.ok() ? jbool(ad.has_byte_fallback) : jstr("NODATA:missing"));
    o.add("has_complete_byte_fallback",
          ad.ok() ? jbool(ad.has_complete_byte_fallback) : jstr("NODATA:missing"));
    o.add("receipt_sha256",
          ad.ok() ? jstr(ad.receipt.sha256) : jstr("NODATA:missing"));
    o.add("bos_id", ad.ok() && ad.special.bos.has_value() ? ju64(*ad.special.bos)
                                                          : jstr("NODATA:missing"));
    o.add("eos_id", ad.ok() && ad.special.eos.has_value() ? ju64(*ad.special.eos)
                                                          : jstr("NODATA:missing"));
    o.add("from_probe_status", jstr(fp.reason));
    return o.str();
}

std::string catalog_json(const ModelAudit & a) {
    const auto & r = a.resolution;
    JObject o;
    o.add("status", jstr(r.reason));
    o.add("matched_builtin", jbool(r.matched_builtin));
    o.add("generic_fallback", jbool(r.generic_fallback));
    o.add("resolved_arch",
          r.status == cyber_llama::catalog::CatalogStatus::Ok ? jstr(r.descriptor.arch)
                                                             : jstr("NODATA:missing"));
    o.add("resolved_model_id",
          r.status == cyber_llama::catalog::CatalogStatus::Ok ? jstr(r.descriptor.model_id)
                                                             : jstr("NODATA:missing"));
    o.add("descriptor_sha256",
          r.status == cyber_llama::catalog::CatalogStatus::Ok
                  ? jstr(cyber_llama::catalog::descriptor_sha256(r.descriptor))
                  : jstr("NODATA:missing"));
    o.add("builtin_descriptor_sha256",
          a.builtin_descriptor_sha.empty() ? jstr("NODATA:missing")
                                          : jstr(a.builtin_descriptor_sha));
    o.add("descriptor_matches_builtin", jbool(a.descriptor_matches_builtin));
    JObject prov;
    prov.add("builtin_recorded_sha256",
             a.builtin_recorded_sha.empty() ? jstr("NODATA:missing")
                                            : jstr(a.builtin_recorded_sha));
    prov.add("computed_file_sha256",
             a.hash.ok ? jstr(a.hash.sha256) : jstr(a.hash.reason));
    std::string sha_check;
    if (a.builtin_recorded_sha.empty()) {
        sha_check = "NODATA:builtin-sha-unobserved";
    } else if (a.scope != HashScope::Full) {
        sha_check = "NODATA:hash-scope-not-full";
    } else if (!a.hash.ok) {
        sha_check = a.hash.reason;
    } else if (a.sha_matches_builtin) {
        sha_check = "OK";
    } else {
        sha_check = "RED:model-sha-mismatch";
    }
    prov.add("sha_cross_check", jstr(sha_check));
    prov.add("sha_matches_builtin", jbool(a.sha_matches_builtin));
    prov.add("builtin_recorded_size_bytes", ju64(a.builtin_recorded_size));
    prov.add("computed_size_bytes", ju64(a.file_size));
    prov.add("size_cross_check",
             a.builtin_recorded_size == 0
                     ? jstr("NODATA:builtin-size-unobserved")
                     : jstr(a.size_matches_builtin ? "OK" : "RED:model-size-mismatch"));
    prov.add("size_matches_builtin", jbool(a.size_matches_builtin));
    o.add("provenance_cross_check", prov.str());
    return o.str();
}

std::string dynamic_arch_json(const ModelAudit & a) {
    const auto & caps = a.dyn.capabilities;
    JObject o;
    o.add("probe_status", jstr(cyber_llama::dynarch::arch_status_reason(a.dyn.status)));
    o.add("probe_reason", jstr(a.dyn.reason));
    o.add("known_family", jbool(a.dyn.known_family));
    o.add("generic_fallback", jbool(a.dyn.generic_fallback));
    o.add("resolved_family", caps.resolved_family.empty() ? jstr("NODATA:missing")
                                                         : jstr(caps.resolved_family));
    o.add("loop_supported", jbool(caps.loop_supported));
    o.add("hop_support", jbool(caps.hop_support));
    o.add("loopable_layer_count", ju64(caps.loopable_layer_count));
    o.add("max_loop_hops", ju64(caps.max_loop_hops));
    o.add("kv_shared_policy", jstr(cyber_llama::dynarch::kv_shared_policy_name(caps.kv_shared_policy)));
    o.add("kv_sharing_supported", jbool(caps.kv_sharing_supported));
    o.add("negotiate_status", jstr(a.negotiation.reason));
    o.add("negotiate_context", ju64(a.negotiation.effective_context));
    o.add("negotiate_loops", ju64(a.negotiation.effective_loops));
    return o.str();
}

std::string onboarding_json(const ModelAudit & a) {
    const auto & r = a.onboard;
    JObject o;
    o.add("status", jstr(r.reason));
    o.add("code_name", jstr(cyber_llama::onboarding::code_name(r.code)));
    o.add("stage", jstr(r.stage));
    o.add("known_arch", jbool(r.known_arch));
    o.add("resolved_arch", r.resolved_arch.empty() ? jstr("NODATA:missing") : jstr(r.resolved_arch));
    o.add("generic_fallback", jbool(r.generic_fallback));
    o.add("metadata_validated", jbool(r.metadata_validated));
    o.add("loop_supported", jbool(r.loop_supported));
    o.add("max_loops", ju64(r.max_loops));
    o.add("effective_loops", ju64(r.effective_loops));
    o.add("hop_supported", jbool(r.hop_supported));
    o.add("max_hops", ju64(r.max_hops));
    o.add("effective_hops", ju64(r.effective_hops));
    o.add("loopable_layers", ju64(r.loopable_layers));
    o.add("loop_begin", ju64(r.loop_begin));
    o.add("loop_end", ju64(r.loop_end));
    o.add("effective_context", ju64(r.effective_context));
    o.add("kv_sharing", jstr(r.kv_sharing));
    o.add("tools_supported", jbool(r.tools_supported));
    o.add("reasoning_supported", jbool(r.reasoning_supported));
    o.add("multimodal_supported", jbool(r.multimodal_supported));
    o.add("compatibility_checked", jbool(r.compatibility_checked));
    o.add("tokenizer_compatible", jbool(r.tokenizer_compatible));
    o.add("tokenizer_type", r.tokenizer_type.empty() ? jstr("NODATA:missing")
                                                     : jstr(r.tokenizer_type));
    o.add("template_compatible", jbool(r.template_compatible));
    o.add("template_fallback", jbool(r.template_fallback));
    o.add("template_family", r.template_family.empty() ? jstr("NODATA:missing")
                                                       : jstr(r.template_family));
    o.add("resource_checked", jbool(r.resource_checked));
    o.add("resource_feasible", jbool(r.resource_feasible));
    o.add("kv_per_token_bytes",
          r.resource_checked ? ju64(r.kv_per_token_bytes) : jstr("NODATA:missing"));
    o.add("hop_feasible", jbool(r.hop_feasible));
    o.add("known_capabilities", jarr([&] {
               std::vector<std::string> v;
               for (const auto & s : r.known_capabilities) v.push_back(jstr(s));
               return v;
           }()));
    o.add("missing_capabilities", jarr([&] {
               std::vector<std::string> v;
               for (const auto & s : r.missing_capabilities) v.push_back(jstr(s));
               return v;
           }()));
    o.add("limitations", jarr([&] {
               std::vector<std::string> v;
               for (const auto & s : r.limitations) v.push_back(jstr(s));
               return v;
           }()));
    o.add("receipt_sha256", r.sha256.empty() ? jstr("NODATA:missing") : jstr(r.sha256));
    o.add("receipt_verified", jbool(a.onboard_verified));
    o.add("receipt_verify_reason", jstr(a.onboard_verify_reason));
    return o.str();
}

std::string fleet_json(const ModelAudit & a) {
    using cyber_llama::fleet::ConformanceStatus;
    const auto & m = a.conf;
    JObject o;
    o.add("status", jstr(m.status == ConformanceStatus::Ok
                                 ? "OK"
                                 : (m.status == ConformanceStatus::NoData ? "NODATA" : "RED")));
    o.add("reason", jstr(m.reason));
    o.add("source_kind", jstr(m.source_kind));
    o.add("generic_fallback", jbool(m.generic_fallback));
    o.add("descriptor_status", jstr(m.descriptor_status));
    o.add("descriptor_sha256", m.descriptor_sha256.empty() ? jstr("NODATA:missing")
                                                           : jstr(m.descriptor_sha256));
    o.add("entry_sha256", m.sha256.empty() ? jstr("NODATA:missing") : jstr(m.sha256));

    JObject g;
    g.add("n_layer", ju64(m.n_layer));
    g.add("d_model", ju64(m.d_model));
    g.add("n_head", ju64(m.n_head));
    g.add("n_head_kv", ju64(m.n_head_kv));
    g.add("n_ctx", ju64(m.n_ctx));
    g.add("n_vocab", ju64(m.n_vocab));
    g.add("n_kv_layers", ju64(m.n_kv_layers));
    g.add("n_attention_layers", ju64(m.n_attention_layers));
    g.add("n_recurrent_layers", ju64(m.n_recurrent_layers));
    g.add("swa_window", ju64(m.swa_window));
    g.add("shared_kv_layers", ju64(m.shared_kv_layers));
    g.add("full_attention_interval", ju64(m.full_attention_interval));
    g.add("n_expert", ju64(m.n_expert));
    g.add("n_expert_used", ju64(m.n_expert_used));
    g.add("head_dim_k", ju64(m.head_dim_k));
    g.add("head_dim_v", ju64(m.head_dim_v));
    g.add("layer_kv_reuse", jbool(m.layer_kv_reuse));
    g.add("is_moe", jbool(m.is_moe));
    g.add("is_ssm", jbool(m.is_ssm));
    g.add("is_hybrid", jbool(m.is_hybrid));
    g.add("has_recurrent_state", jbool(m.has_recurrent_state));
    g.add("recurrent_kind", jstr(m.recurrent_kind));
    g.add("kv_sharing", jstr(m.kv_sharing));
    o.add("geometry", g.str());

    JObject loop;
    loop.add("eligible", jbool(m.loop_eligible));
    loop.add("reason", jstr(m.loop_reason));
    loop.add("core_begin", ju64(m.loop_core_begin));
    loop.add("core_end", ju64(m.loop_core_end));
    loop.add("max_loops", ju64(m.max_loops));
    o.add("loop", loop.str());

    JObject hop;
    hop.add("eligible", jbool(m.hop_eligible));
    hop.add("reason", jstr(m.hop_reason));
    hop.add("min_window", ju64(m.hop_min_window));
    hop.add("max_window", ju64(m.hop_max_window));
    hop.add("shared_kv_allowed", jbool(m.hop_shared_kv_allowed));
    hop.add("gated_kv_allowed", jbool(m.hop_gated_kv_allowed));
    hop.add("max_kv_ratio", jd(m.hop_max_kv_ratio));
    hop.add("plan_status", jstr(m.hop_plan_status));
    hop.add("plan_reason", jstr(m.hop_plan_reason));
    hop.add("plan_hops", ju64(m.hop_plan_hops));
    hop.add("plan_kv_ratio", jd(m.hop_plan_kv_ratio));
    hop.add("plan_digest", m.hop_plan_digest.empty() ? jstr("NODATA:missing")
                                                     : jstr(m.hop_plan_digest));
    o.add("hop", hop.str());

    JObject rope;
    rope.add("status", jstr(m.rope_status));
    rope.add("reason", jstr(m.rope_reason));
    rope.add("rope_dim", ju64(m.rope_dim));
    rope.add("freq_base", jd(m.rope_freq_base));
    rope.add("scaling", jstr(m.rope_scaling));
    rope.add("context_status", jstr(m.context_status));
    rope.add("context_reason", jstr(m.context_reason));
    rope.add("context_native", ju64(m.context_native));
    rope.add("context_requested", ju64(m.context_requested));
    rope.add("context_admissible", ju64(m.context_admissible));
    rope.add("kv_bytes_per_token", ju64(m.context_kv_bytes_per_token));
    rope.add("kv_bytes_used", ju64(m.context_kv_bytes_used));
    o.add("rope_context", rope.str());

    JObject res;
    res.add("status", jstr(m.resource_status));
    res.add("reason", jstr(m.resource_reason));
    res.add("kv_base_bytes_per_token", ju64(m.kv_base_bytes_per_token));
    res.add("kv_looped_bytes_per_token", ju64(m.kv_looped_bytes_per_token));
    res.add("kv_loop_ratio", jd(m.kv_loop_ratio));
    res.add("kv_loop_guard_ok", jbool(m.kv_loop_guard_ok));
    res.add("parallel_cap_status", jstr(m.parallel_cap_status));
    res.add("parallel_cap_reason", jstr(m.parallel_cap_reason));
    res.add("parallel_cap", ju64(m.parallel_cap));
    o.add("resource", res.str());

    JObject arch;
    arch.add("status", jstr(m.arch_probe_status));
    arch.add("family", m.arch_family.empty() ? jstr("NODATA:missing") : jstr(m.arch_family));
    arch.add("known_family", jbool(m.arch_known_family));
    arch.add("loop_supported", jbool(m.arch_loop_supported));
    arch.add("hop_support", jbool(m.arch_hop_support));
    arch.add("kv_shared_policy", jstr(m.arch_kv_shared_policy));
    o.add("dynamic_arch_cross_check", arch.str());

    JObject reg;
    reg.add("status", jstr(m.registry_status));
    reg.add("reason", jstr(m.registry_reason));
    reg.add("catalog_resolved", jbool(m.registry_catalog_resolved));
    reg.add("catalog_matched", jbool(m.registry_catalog_matched));
    reg.add("arch_resolved", jbool(m.registry_arch_resolved));
    reg.add("admitted", jbool(m.registry_admitted));
    reg.add("digest", m.registry_digest.empty() ? jstr("NODATA:missing")
                                               : jstr(m.registry_digest));
    o.add("registry", reg.str());

    JObject ro;
    ro.add("training", jbool(m.readonly.training));
    ro.add("training_reason", jstr(m.readonly.training_reason));
    ro.add("calibration", jbool(m.readonly.calibration));
    ro.add("calibration_reason", jstr(m.readonly.calibration_reason));
    o.add("readonly_compatibility", ro.str());
    return o.str();
}

std::string model_json(const ModelAudit & a) {
    JObject o;
    o.add("model_key", jstr(a.key));
    o.add("display_name", jstr(a.display));
    o.add("file", jstr(basename_of(a.rel_path)));
    o.add("label", jstr(a.label));
    JObject id;
    id.add("exists", jbool(a.exists));
    id.add("size_bytes", a.exists ? ju64(a.file_size) : jstr("NODATA:missing"));
    id.add("sha256", a.hash.ok ? jstr(a.hash.sha256) : jstr(a.hash.reason));
    id.add("sha_scope", jstr(hash_scope_name(a.scope)));
    id.add("sha_bytes_hashed", a.hash.ok ? ju64(a.hash.bytes) : jstr("NODATA:missing"));
    o.add("file_identity", id.str());

    JObject p;
    p.add("status", jstr(a.probe.reason));
    p.add("detail", a.probe.detail.empty() ? jstr("") : jstr(truncate_text(a.probe.detail, 160)));
    p.add("bytes_consumed", a.probe.bytes_consumed == 0
                                    ? jstr("NODATA:missing")
                                    : ju64(a.probe.bytes_consumed));
    p.add("file_size_bytes", a.probe.file_size_bytes == 0
                                     ? jstr("NODATA:missing")
                                     : ju64(a.probe.file_size_bytes));
    p.add("geometry", probe_geometry_json(a.probe));
    p.add("flags", probe_flags_json(a.probe));
    o.add("gguf_probe", p.str());

    o.add("vocab", vocab_json(a));
    o.add("model_catalog", catalog_json(a));
    o.add("dynamic_arch", dynamic_arch_json(a));
    o.add("model_onboarding", onboarding_json(a));
    o.add("fleet_conformance", fleet_json(a));

    std::vector<std::string> nodata = a.nodata;
    std::sort(nodata.begin(), nodata.end());
    nodata.erase(std::unique(nodata.begin(), nodata.end()), nodata.end());
    std::vector<std::string> nodata_json;
    for (const auto & s : nodata) {
        nodata_json.push_back(jstr(s));
    }
    o.add("nodata_reasons", jarr(nodata_json));
    return o.str();
}

// ---------------------------------------------------------------------------
// Controls: matched known path and generic/absent fallback path
// ---------------------------------------------------------------------------

struct ControlRow {
    std::string id;
    std::string expectation;
    std::string status;
    std::string reason;
    bool passed = false;
    std::string evidence_sha256;
};

cyber_llama::catalog::RawMetadata synthetic_unseen_metadata() {
    using cyber_llama::catalog::RawMetadata;
    RawMetadata m;
    m.architecture = "acme_x";
    m.file_type = 7;
    m.n_layer = 12;
    m.n_embd = 768;
    m.n_head = 12;
    m.n_head_kv = 4;
    m.n_ctx = 8192;
    m.n_vocab = 32000;
    m.rope_type = "neox";
    m.rope_freq_base = 10000.0;
    m.rope_dim = 64;
    m.rope_scaling = "none";
    return m;
}

std::vector<ControlRow> run_controls() {
    using namespace cyber_llama;
    std::vector<ControlRow> rows;

    auto add = [&rows](const std::string & id, const std::string & expectation,
                       bool passed, const std::string & status,
                       const std::string & reason, const std::string & sha) {
        ControlRow r;
        r.id = id;
        r.expectation = expectation;
        r.passed = passed;
        r.status = status;
        r.reason = reason;
        r.evidence_sha256 = sha;
        rows.push_back(std::move(r));
    };

    // 1-2: matched known builtins (both sides of the fleet).
    for (const char * arch : {"lfm2", "qwen35"}) {
        const fleet::ModelConformance m = fleet::evaluate_builtin(arch);
        const bool passed = m.ok() && m.arch == arch && m.source_kind == "builtin-descriptor";
        add(std::string("known-builtin:") + arch,
            "OBSERVED:builtin descriptor evaluates OK",
            passed, m.reason, m.reason, m.sha256);
    }

    // 3: conservative generic fallback for an unseen architecture.
    {
        const fleet::ModelConformance m =
                fleet::evaluate_metadata(synthetic_unseen_metadata());
        const bool passed = m.status == fleet::ConformanceStatus::NoData &&
                            m.generic_fallback &&
                            m.reason == "NODATA:generic-fallback-metadata-only";
        add("generic-fallback:unseen-arch",
            "NODATA:generic-fallback-metadata-only with no loop/hop promise",
            passed, "NODATA", m.reason, m.sha256);
    }

    // 4: absent architecture metadata fails closed with a typed reason.
    {
        const fleet::ModelConformance m =
                fleet::evaluate_metadata(catalog::RawMetadata{});
        const bool passed = !m.ok() && (starts_with(m.reason, "NODATA:") ||
                                        starts_with(m.reason, "RED:"));
        add("absent-metadata:empty",
            "typed NODATA/RED, never a synthetic descriptor",
            passed, starts_with(m.reason, "RED:") ? "RED" : "NODATA", m.reason, m.sha256);
    }

    // 5: unknown builtin name is never invented.
    {
        const fleet::ModelConformance m = fleet::evaluate_builtin("acme-none");
        const bool passed = !m.ok();
        add("unknown-builtin:acme-none",
            "NODATA:<reason>, no synthetic descriptor",
            passed, "NODATA", m.reason, m.sha256);
    }

    // 6: catalog matched-known control (architecture alone resolves).
    {
        catalog::RawMetadata meta;
        meta.architecture = "lfm2";
        const catalog::Resolution res = catalog::resolve_metadata(meta);
        const bool passed = res.status == catalog::CatalogStatus::Ok &&
                            res.matched_builtin && !res.generic_fallback;
        add("catalog-known:lfm2",
            "OK:builtin match from architecture alone",
            passed,
            res.status == catalog::CatalogStatus::Ok ? "OK" : "NODATA",
            res.reason,
            res.status == catalog::CatalogStatus::Ok
                    ? catalog::descriptor_sha256(res.descriptor)
                    : std::string());
    }

    // 7: catalog incomplete metadata is typed, not filled.
    {
        catalog::RawMetadata meta;
        meta.architecture = "acme_x";
        const catalog::Resolution res = catalog::resolve_metadata(meta);
        const bool passed =
                res.status == catalog::CatalogStatus::InsufficientMetadata;
        add("catalog-incomplete:acme-x",
            "NODATA:missing-<field> for an unseen arch without geometry",
            passed, "NODATA", res.reason, std::string());
    }

    // 8: onboarding generic fallback receipt (resource plan not required).
    {
        onboarding::ModelMetadata gm;
        gm.architecture = "acme_x";
        gm.n_layers = 12;
        gm.n_embd = 768;
        gm.n_heads = 12;
        gm.n_kv_heads = 4;
        gm.context_length = 8192;
        gm.vocab_size = 32000;
        gm.file_type = 7;
        gm.quantization = "Q8_0";
        gm.tokenizer_type = "bpe";
        onboarding::OnboardOptions opt;
        opt.require_resource_plan = false;
        const onboarding::OnboardReceipt rec = onboarding::onboard_metadata(
                gm, {}, {}, onboarding::OnboardingRegistry::builtin(), opt);
        std::string vreason;
        const bool verified = onboarding::verify_receipt(rec, &vreason);
        const bool passed = rec.generic_fallback && !rec.known_arch && verified;
        add("onboarding-generic:acme-x",
            "generic fallback receipt, sealed and verified",
            passed, "NODATA", rec.reason, rec.sha256);
    }
    return rows;
}

std::string control_json(const ControlRow & c) {
    JObject o;
    o.add("id", jstr(c.id));
    o.add("expectation", jstr(c.expectation));
    o.add("status", jstr(c.status));
    o.add("reason", jstr(c.reason));
    o.add("passed", jbool(c.passed));
    o.add("evidence_sha256",
          c.evidence_sha256.empty() ? jstr("NODATA:missing") : jstr(c.evidence_sha256));
    return o.str();
}

// ---------------------------------------------------------------------------
// Provenance / limits
// ---------------------------------------------------------------------------

const char * const kProvenanceSources[] = {
    "include/cyber_llama_ext.h",
    "src/cyber_llama_ext.cpp",
    "include/cyber_llama/fleet_conformance.hpp",
    "include/cyber_llama/model_catalog.hpp",
    "include/cyber_llama/gguf_probe.hpp",
    "include/cyber_llama/gguf_vocab.hpp",
    "include/cyber_llama/dynamic_arch.hpp",
    "include/cyber_llama/model_onboarding.hpp",
    "src/cyber/fleet_conformance.cpp",
    "src/cyber/hop_compiler.cpp",
    "src/cyber/model_catalog.cpp",
    "src/cyber/model_provenance.cpp",
    "src/cyber/model_registry_runtime.cpp",
    "src/cyber/resource_planner.cpp",
    "src/cyber/rope_context.cpp",
    "src/cyber/dynamic_arch.cpp",
    "src/cyber/gguf_probe.cpp",
    "src/cyber/gguf_vocab.cpp",
    "src/cyber/token_codec.cpp",
    "src/cyber/model_onboarding.cpp",
    kToolSourceRel,
};

std::string source_hash_json(const std::string & repo_root, const std::string & rel) {
    JObject o;
    o.add("path", jstr(rel));
    std::string text;
    if (!repo_root.empty() && read_file_text(repo_root + "/" + rel, &text)) {
        o.add("sha256", jstr(cyber_llama::catalog::sha256_hex(text)));
        o.add("bytes", ju64(text.size()));
    } else {
        o.add("sha256", jstr("NODATA:missing"));
        o.add("bytes", jstr("NODATA:missing"));
    }
    return o.str();
}

std::vector<std::string> limit_strings() {
    return {
        "metadata-only: GGUF header/metadata/tokenizer metadata is read; tensor payload bytes are never parsed or loaded",
        "no model weights loaded, no inference, no GPU, no network",
        "file SHA is a read-only streamed identity hash (full file by default, bounded header scope optional), not a model load",
        "no quality, accuracy, throughput or latency claim is made",
        "KV byte figures are deterministic metadata proxies, not measured VRAM",
        "ABI check introspects the existing build/bin/libllama.so only",
        "runtime is bounded by the caller (timeout 120s); no wall clock is read by the tool",
        "receipt contains no raw GGUF metadata, tokenizer tokens, chat templates, prompts or secrets",
        "the receipt seal is an unkeyed SHA-256 payload digest for tamper detection, not a signature",
        "five local GGUF models only; nothing is downloaded",
    };
}

// ---------------------------------------------------------------------------
// Receipt sealing / verification
// ---------------------------------------------------------------------------

bool is_hex64(const std::string & s) {
    if (s.size() != 64) {
        return false;
    }
    for (const char c : s) {
        const bool digit = c >= '0' && c <= '9';
        const bool lower = c >= 'a' && c <= 'f';
        if (!digit && !lower) {
            return false;
        }
    }
    return true;
}

bool is_space_char(char c) {
    return c == ' ' || c == '\t' || c == '\n' || c == '\r';
}

// Extracts the exact payload substring and the stored digest from a receipt
// written by this tool. The payload is the last field and must be a balanced
// JSON object.
bool extract_receipt_payload(const std::string & text, std::string * payload,
                             std::string * digest, std::string * reason) {
    auto fail = [reason](const char * why) {
        if (reason != nullptr) {
            *reason = why;
        }
        return false;
    };
    const size_t dk = text.find("\"payload_sha256\"");
    if (dk == std::string::npos) {
        return fail("RED:missing-payload-sha256");
    }
    const size_t dc = text.find(':', dk);
    if (dc == std::string::npos) {
        return fail("RED:malformed-payload-sha256");
    }
    size_t q1 = text.find('"', dc + 1);
    if (q1 == std::string::npos) {
        return fail("RED:malformed-payload-sha256");
    }
    const size_t q2 = text.find('"', q1 + 1);
    if (q2 == std::string::npos) {
        return fail("RED:malformed-payload-sha256");
    }
    const std::string stored = text.substr(q1 + 1, q2 - q1 - 1);
    if (!is_hex64(stored)) {
        return fail("RED:malformed-payload-sha256");
    }
    if (digest != nullptr) {
        *digest = stored;
    }

    const size_t pk = text.find("\"payload\"", q2);
    if (pk == std::string::npos) {
        return fail("RED:missing-payload");
    }
    const size_t pc = text.find(':', pk);
    if (pc == std::string::npos) {
        return fail("RED:malformed-payload");
    }
    size_t start = pc + 1;
    while (start < text.size() && is_space_char(text[start])) {
        ++start;
    }
    if (start >= text.size() || text[start] != '{') {
        return fail("RED:malformed-payload");
    }
    size_t i = start;
    int depth = 0;
    bool in_string = false;
    bool escaped = false;
    bool closed = false;
    for (; i < text.size(); ++i) {
        const char ch = text[i];
        if (in_string) {
            if (escaped) {
                escaped = false;
            } else if (ch == '\\') {
                escaped = true;
            } else if (ch == '"') {
                in_string = false;
            }
            continue;
        }
        if (ch == '"') {
            in_string = true;
        } else if (ch == '{') {
            ++depth;
        } else if (ch == '}') {
            --depth;
            if (depth == 0) {
                ++i;
                closed = true;
                break;
            }
            if (depth < 0) {
                return fail("RED:malformed-payload");
            }
        }
    }
    if (!closed) {
        return fail("RED:malformed-payload");
    }
    size_t tail = i;
    while (tail < text.size() && is_space_char(text[tail])) {
        ++tail;
    }
    if (tail >= text.size() || text[tail] != '}') {
        return fail("RED:trailing-content");
    }
    ++tail;
    while (tail < text.size() && is_space_char(text[tail])) {
        ++tail;
    }
    if (tail != text.size()) {
        return fail("RED:trailing-content");
    }
    if (payload != nullptr) {
        *payload = text.substr(start, i - start);
    }
    return true;
}

int run_verify(const std::string & path) {
    std::string text;
    if (!read_file_text(path, &text)) {
        std::fprintf(stderr, "NODATA:receipt-unavailable:%s\n", path.c_str());
        return 5;
    }
    std::string payload;
    std::string digest;
    std::string reason;
    if (!extract_receipt_payload(text, &payload, &digest, &reason)) {
        std::fprintf(stderr, "%s\n", reason.c_str());
        return 3;
    }
    if (!starts_with(payload, "{\"schema\":")) {
        std::fprintf(stderr, "RED:malformed-payload\n");
        return 3;
    }
    const std::string actual = cyber_llama::model_provenance::sha256_hex(payload);
    if (actual != digest) {
        std::printf("RED:tamper payload_sha256 stored=%s actual=%s\n",
                    digest.c_str(), actual.c_str());
        return 2;
    }
    std::printf("OK:receipt-verified payload_sha256=%s payload_bytes=%zu\n",
                digest.c_str(), payload.size());
    return 0;
}

// ---------------------------------------------------------------------------
// CLI + audit driver
// ---------------------------------------------------------------------------

struct Options {
    std::string models_root;
    std::string repo_root = ".";
    std::string receipt;
    std::string abi_header;
    std::string abi_source;
    std::string abi_binary;
    HashScope scope = HashScope::Header;
    bool print_json = false;
    bool quiet = false;
    bool self_test_abi = false;
    bool require_abi_ok = false;
};

void usage(std::FILE * out) {
    std::fprintf(out,
                 "usage: cyber_llama_capability_audit --models-root DIR [--repo-root DIR]\n"
                 "       [--receipt FILE] [--hash-scope full|header|none] [--json] [--quiet]\n"
                 "       [--abi-header FILE] [--abi-source FILE] [--abi-binary FILE]\n"
                 "       [--require-abi-ok]\n"
                 "       cyber_llama_capability_audit --self-test-abi\n"
                 "       cyber_llama_capability_audit --verify-receipt FILE\n");
}

bool write_receipt_atomic(const std::string & path, const std::string & text) {
    const std::string tmp = path + ".tmp";
    {
        std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
        if (!out) {
            return false;
        }
        out.write(text.data(), static_cast<std::streamsize>(text.size()));
        if (!out.good()) {
            return false;
        }
    }
    return std::rename(tmp.c_str(), path.c_str()) == 0;
}

int run_audit(const Options & opt) {
    std::vector<ModelAudit> audits;
    audits.reserve(kModelCount);
    for (size_t i = 0; i < kModelCount; ++i) {
        audits.push_back(audit_one(kModelSpecs[i], opt.models_root, opt.scope));
    }

    std::vector<cyber_llama::fleet::ModelConformance> entries;
    for (const ModelAudit & a : audits) {
        entries.push_back(a.conf);
    }
    const cyber_llama::fleet::ConformanceRequest freq;
    cyber_llama::fleet::FleetReport report =
            cyber_llama::fleet::make_fleet_report(entries, freq);
    const bool report_verified = cyber_llama::fleet::verify_fleet_report(report);

    const std::vector<ControlRow> controls = run_controls();
    const AbiCheck abi = run_abi_check(
            opt.repo_root,
            opt.abi_header.empty() ? kDefaultAbiHeaderRel : opt.abi_header,
            opt.abi_source.empty() ? kDefaultAbiSourceRel : opt.abi_source,
            opt.abi_binary.empty() ? kDefaultAbiBinaryRel : opt.abi_binary);

    // Summary counters.
    uint32_t probe_ok = 0;
    uint32_t hash_ok = 0;
    uint32_t vocab_ok = 0;
    uint32_t catalog_matched = 0;
    uint32_t catalog_nodata = 0;
    uint32_t onboarding_ok = 0;
    uint32_t fleet_ok = 0;
    uint32_t fleet_nodata = 0;
    uint32_t fleet_red = 0;
    uint32_t controls_passed = 0;
    for (const ModelAudit & a : audits) {
        probe_ok += a.probe_ok ? 1u : 0u;
        hash_ok += a.hash.ok ? 1u : 0u;
        vocab_ok += a.vocab_adapter.ok() ? 1u : 0u;
        catalog_matched += a.resolution.matched_builtin ? 1u : 0u;
        catalog_nodata += a.resolution.status == cyber_llama::catalog::CatalogStatus::Ok
                                  ? 0u
                                  : 1u;
        onboarding_ok += a.onboard.ok() ? 1u : 0u;
        fleet_ok += a.conf.ok() ? 1u : 0u;
        fleet_nodata += a.conf.status == cyber_llama::fleet::ConformanceStatus::NoData ? 1u : 0u;
        fleet_red += a.conf.status == cyber_llama::fleet::ConformanceStatus::Red ? 1u : 0u;
    }
    for (const ControlRow & c : controls) {
        controls_passed += c.passed ? 1u : 0u;
    }

    // Global typed-absence list (bounded, deduplicated, sorted).
    std::set<std::string> nodata_set;
    for (const ModelAudit & a : audits) {
        for (const std::string & s : a.nodata) {
            nodata_set.insert(a.key + ":" + s);
        }
    }
    if (!abi.status.empty() && abi.status != "OK") {
        nodata_set.insert("abi:" + abi.status);
    }
    for (const ControlRow & c : controls) {
        if (!c.passed) {
            nodata_set.insert("control:" + c.id + ":" + c.reason);
        }
    }

    // Provenance.
    std::vector<std::string> source_hashes;
    for (const char * rel : kProvenanceSources) {
        source_hashes.push_back(source_hash_json(opt.repo_root, rel));
    }
    std::vector<std::string> model_hashes;
    for (const ModelAudit & a : audits) {
        JObject o;
        o.add("model_key", jstr(a.key));
        o.add("file", jstr(basename_of(a.rel_path)));
        o.add("size_bytes", a.exists ? ju64(a.file_size) : jstr("NODATA:missing"));
        o.add("sha256", a.hash.ok ? jstr(a.hash.sha256) : jstr(a.hash.reason));
        o.add("sha_scope", jstr(hash_scope_name(opt.scope)));
        model_hashes.push_back(o.str());
    }

    JObject prov;
    prov.add("tool", jstr(kToolName));
    prov.add("tool_source", jstr(kToolSourceRel));
    prov.add("source_hashes", jarr(source_hashes));
    prov.add("model_hashes", jarr(model_hashes));
    prov.add("abi_header", jstr(abi.header_path));
    prov.add("abi_binary", jstr(abi.binary_path));

    JObject summary;
    summary.add("models_total", ju64(audits.size()));
    summary.add("models_probe_ok", ju64(probe_ok));
    summary.add("models_hash_ok", ju64(hash_ok));
    summary.add("models_vocab_ok", ju64(vocab_ok));
    summary.add("models_catalog_matched", ju64(catalog_matched));
    summary.add("models_catalog_nodata", ju64(catalog_nodata));
    summary.add("models_onboarding_ok", ju64(onboarding_ok));
    summary.add("fleet_ok", ju64(fleet_ok));
    summary.add("fleet_nodata", ju64(fleet_nodata));
    summary.add("fleet_red", ju64(fleet_red));
    summary.add("fleet_report_verified", jbool(report_verified));
    summary.add("fleet_report_sha256", jstr(report.sha256));
    summary.add("controls_total", ju64(controls.size()));
    summary.add("controls_passed", ju64(controls_passed));
    summary.add("abi_check", jstr(abi.status));
    summary.add("abi_ok", jbool(abi.status == "OK"));
    summary.add("abi_header_version", abi.header_abi_version > 0
                                              ? ji64(abi.header_abi_version)
                                              : jstr("NODATA:unresolved"));
    summary.add("abi_binary_version", abi.binary_abi_version >= 0
                                              ? ji64(abi.binary_abi_version)
                                              : jstr("NODATA:unresolved"));
    summary.add("abi_declared_symbols", abi.header_available
                                                ? ju64(abi.declared.size())
                                                : jstr("NODATA:missing"));
    summary.add("abi_exported_symbols", abi.binary_available
                                                ? ju64(abi.exported.size())
                                                : jstr("NODATA:missing"));
    summary.add("abi_resolved_symbols", abi.binary_available
                                                ? ju64(abi.resolved.size())
                                                : jstr("NODATA:missing"));
    summary.add("abi_additive_symbols", ju64(abi.additive.size()));
    summary.add("abi_missing_symbols", ju64(abi.missing.size()));

    std::vector<std::string> nodata_json;
    for (const std::string & s : nodata_set) {
        nodata_json.push_back(jstr(s));
    }
    std::vector<std::string> limits_json;
    for (const std::string & s : limit_strings()) {
        limits_json.push_back(jstr(s));
    }

    std::vector<std::string> model_rows;
    for (const ModelAudit & a : audits) {
        model_rows.push_back(model_json(a));
    }
    std::vector<std::string> control_rows;
    for (const ControlRow & c : controls) {
        control_rows.push_back(control_json(c));
    }
    std::vector<std::string> keys;
    for (const ModelSpec & s : kModelSpecs) {
        keys.push_back(jstr(s.key));
    }

    JObject payload;
    payload.add("schema", jstr(kReceiptSchema));
    payload.add("tool", jstr(kToolName));
    payload.add("evidence_label", jstr("metadata-only/no-weight-load"));
    payload.add("hash_scope", jstr(hash_scope_name(opt.scope)));
    payload.add("models_root", jstr(opt.models_root));
    payload.add("model_order", jarr(keys));
    payload.add("abi", abi_json(abi));
    payload.add("models", jarr(model_rows));
    payload.add("controls", jarr(control_rows));
    payload.add("summary", summary.str());
    payload.add("nodata", jarr(nodata_json));
    payload.add("limits", jarr(limits_json));
    payload.add("provenance", prov.str());
    const std::string payload_text = payload.str();

    const std::string digest =
            cyber_llama::model_provenance::sha256_hex(payload_text);
    const std::string receipt_text =
            "{\"schema\":" + jstr(kReceiptSchema) +
            ",\"payload_sha256\":\"" + digest + "\",\"payload\":" + payload_text + "}\n";

    // Internal seal check before persisting anything.
    {
        std::string vpayload;
        std::string vdigest;
        std::string vreason;
        if (!extract_receipt_payload(receipt_text, &vpayload, &vdigest, &vreason) ||
            cyber_llama::model_provenance::sha256_hex(vpayload) != vdigest) {
            std::fprintf(stderr, "RED:internal-seal-check-failed\n");
            return 4;
        }
    }

    if (!opt.receipt.empty() && !write_receipt_atomic(opt.receipt, receipt_text)) {
        std::fprintf(stderr, "NODATA:receipt-write-failed:%s\n", opt.receipt.c_str());
        return 4;
    }
    if (opt.print_json) {
        std::printf("%s\n", payload_text.c_str());
    }
    if (!opt.quiet) {
        std::printf("cyber-llama-capability-audit: models=%zu probe_ok=%u fleet(ok=%u nodata=%u red=%u) controls=%u/%zu abi=%s\n",
                    audits.size(), probe_ok, fleet_ok, fleet_nodata, fleet_red,
                    controls_passed, controls.size(), abi.status.c_str());
        for (const ModelAudit & a : audits) {
            std::printf("  %-20s %-14s fleet=%-8s cat=%s\n", a.key.c_str(),
                        a.label.c_str(), a.conf.reason.c_str(),
                        a.resolution.reason.c_str());
        }
        if (!nodata_set.empty()) {
            std::printf("  typed absence (bounded): %zu entries\n", nodata_set.size());
        }
        std::printf("  payload_sha256=%s\n", digest.c_str());
        if (!opt.receipt.empty()) {
            std::printf("  receipt=%s\n", opt.receipt.c_str());
        }
    }
    if (opt.require_abi_ok && abi.status != "OK") {
        std::fprintf(stderr, "RED:abi-required-ok:observed=%s\n", abi.status.c_str());
        return 6;
    }
    return 0;
}

// ---------------------------------------------------------------------------
// ABI self-test (fixtures only; no models, no shared build)
// ---------------------------------------------------------------------------

int run_abi_self_test() {
    int checks = 0;
    int failures = 0;
    auto check = [&checks, &failures](bool cond, const char * what) {
        ++checks;
        if (!cond) {
            ++failures;
            std::printf("FAIL %s\n", what);
        }
    };

    {
        const std::string header =
                "/* Returns the ABI version of the cyber-llama extension surface (8). */\n"
                "CYBER_LLAMA_EXT_API int32_t cyber_llama_ext_abi_version(void);\n"
                "/* v7: loop config */\n"
                "CYBER_LLAMA_EXT_API int32_t cyber_llama_set_loop_config(void * ctx);\n"
                "/* ===== ABI v8: MPS-KV seam ===== */\n"
                "CYBER_LLAMA_EXT_API int32_t cyber_llama_mps_kv_compress_block(void);\n";
        const AbiHeaderParse p = parse_abi_header(header);
        check(p.ok, "header parse ok");
        check(p.declarations.size() == 3, "header declaration count");
        check(p.version_from_doc == 8, "header doc version");
        check(p.version_from_tags == 8, "header max tag version");
        check(p.tags_monotonic, "header tags monotonic");
        auto version_of = [&p](const char * name) -> int32_t {
            for (const AbiDeclaration & d : p.declarations) {
                if (d.name == name) {
                    return d.version;
                }
            }
            return -1;
        };
        check(version_of("cyber_llama_mps_kv_compress_block") == 8,
              "v8 symbol tagged 8");
        check(version_of("cyber_llama_set_loop_config") == 7,
              "v7 symbol tagged 7");
    }
    {
        // Duplicate declarations collapse; absent version metadata stays typed.
        const std::string header =
                "CYBER_LLAMA_EXT_API int32_t cyber_llama_a(void);\n"
                "CYBER_LLAMA_EXT_API int32_t cyber_llama_a(void);\n";
        const AbiHeaderParse p = parse_abi_header(header);
        check(p.declarations.size() == 1, "duplicate declaration deduplicated");
        check(p.version_from_doc == 0 && p.version_from_tags == 0,
              "no version metadata stays unresolved");
    }
    {
        const std::string source =
                "CYBER_LLAMA_EXT_API int32_t cyber_llama_ext_abi_version(void) {\n"
                "    return 8;\n"
                "}\n";
        check(parse_source_abi_version(source) == 8, "source return version");
        check(parse_source_abi_version("int x = 1;\n") == 0,
              "source without definition is unresolved");
    }
    {
        // Header ahead of the binary: additive symbols are missing, not OK.
        const std::vector<std::string> declared = {"a", "b", "c", "d", "e", "f"};
        const std::vector<std::string> exported = {"a", "b", "c", "d"};
        const std::vector<std::string> resolved = exported;
        const AbiClassification c = classify_abi(declared, exported, resolved, 8, 7);
        check(!c.version_ok, "v8 header vs v7 binary is not version-ok");
        check(c.missing.size() == 2, "v8 delta counted as missing");
        check(c.additive.size() == 2, "v8 delta reported additive");
        check(c.undeclared.empty(), "no undeclared exports");
        check(!c.surface_ok, "drifted surface is not ok");
    }
    {
        const std::vector<std::string> all = {"a", "b", "c", "d"};
        const AbiClassification c = classify_abi(all, all, all, 8, 8);
        check(c.version_ok && c.symbols_ok && c.resolution_ok && c.surface_ok,
              "matching v8 header and binary is ok");
        check(c.additive.empty() && c.missing.empty(),
              "matching sets have no delta");
    }
    {
        // A symbol removed from the binary and another added: both directions
        // are reported.
        const std::vector<std::string> declared = {"a", "b", "c"};
        const std::vector<std::string> exported = {"a", "b", "d"};
        const std::vector<std::string> resolved = {"a", "b"};
        const AbiClassification c = classify_abi(declared, exported, resolved, 8, 8);
        check(c.missing == std::vector<std::string>({"c"}), "missing symbol named");
        check(c.undeclared == std::vector<std::string>({"d"}),
              "undeclared export named");
        check(c.unresolved == std::vector<std::string>({"c"}),
              "unresolved symbol named");
        check(!c.symbols_ok && !c.resolution_ok, "drift fails closed");
    }
    {
        // Binary ahead of the header: exports are undeclared.
        const std::vector<std::string> declared = {"a", "b"};
        const std::vector<std::string> exported = {"a", "b", "c"};
        const AbiClassification c = classify_abi(declared, exported, declared, 7, 8);
        check(!c.version_ok, "v7 header vs v8 binary is not version-ok");
        check(c.undeclared.size() == 1 && c.missing.empty(),
              "binary-ahead drift is undeclared-only");
    }

    std::printf("self-test-abi: checks=%d failures=%d\n", checks, failures);
    return failures == 0 ? 0 : 1;
}

} // namespace

int main(int argc, char ** argv) {
    Options opt;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--models-root" && i + 1 < argc) {
            opt.models_root = argv[++i];
        } else if (arg == "--repo-root" && i + 1 < argc) {
            opt.repo_root = argv[++i];
        } else if (arg == "--receipt" && i + 1 < argc) {
            opt.receipt = argv[++i];
        } else if (arg == "--verify-receipt" && i + 1 < argc) {
            return run_verify(argv[++i]);
        } else if (arg == "--hash-scope" && i + 1 < argc) {
            const std::string scope = argv[++i];
            if (scope == "full") {
                opt.scope = HashScope::Full;
            } else if (scope == "header") {
                opt.scope = HashScope::Header;
            } else if (scope == "none") {
                opt.scope = HashScope::None;
            } else {
                std::fprintf(stderr, "NODATA:invalid-argument:--hash-scope %s\n",
                             scope.c_str());
                return 1;
            }
        } else if (arg == "--abi-header" && i + 1 < argc) {
            opt.abi_header = argv[++i];
        } else if (arg == "--abi-source" && i + 1 < argc) {
            opt.abi_source = argv[++i];
        } else if (arg == "--abi-binary" && i + 1 < argc) {
            opt.abi_binary = argv[++i];
        } else if (arg == "--self-test-abi") {
            opt.self_test_abi = true;
        } else if (arg == "--require-abi-ok") {
            opt.require_abi_ok = true;
        } else if (arg == "--json") {
            opt.print_json = true;
        } else if (arg == "--quiet") {
            opt.quiet = true;
        } else if (arg == "-h" || arg == "--help") {
            usage(stdout);
            return 0;
        } else {
            std::fprintf(stderr, "NODATA:invalid-argument:%s\n", arg.c_str());
            usage(stderr);
            return 1;
        }
    }
    if (opt.self_test_abi) {
        return run_abi_self_test();
    }
    if (opt.models_root.empty()) {
        std::fprintf(stderr, "NODATA:missing-argument:--models-root\n");
        usage(stderr);
        return 1;
    }
    return run_audit(opt);
}
