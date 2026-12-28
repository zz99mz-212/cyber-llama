// Clean-room deterministic model onboarding + capability negotiation prototype
// (R254). Classical CPU, C++17 standard library only. See
// include/cyber_llama/model_onboarding.hpp for the claim boundary.

#include "cyber_llama/model_onboarding.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <set>
#include <utility>

namespace cyber_llama {
namespace onboarding {

namespace {

// ---------------------------------------------------------------------------
// Small string / token helpers
// ---------------------------------------------------------------------------

std::string trim_ascii(const std::string & s) {
    size_t b = 0;
    size_t e = s.size();
    while (b < e) {
        const unsigned char c = static_cast<unsigned char>(s[b]);
        if (c != ' ' && c != '\t' && c != '\n' && c != '\r' && c != '\f' &&
            c != '\v') {
            break;
        }
        ++b;
    }
    while (e > b) {
        const unsigned char c = static_cast<unsigned char>(s[e - 1u]);
        if (c != ' ' && c != '\t' && c != '\n' && c != '\r' && c != '\f' &&
            c != '\v') {
            break;
        }
        --e;
    }
    return s.substr(b, e - b);
}

std::string lower_ascii(std::string s) {
    for (char & c : s) {
        if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
    }
    return s;
}

std::string upper_ascii(std::string s) {
    for (char & c : s) {
        if (c >= 'a' && c <= 'z') c = static_cast<char>(c - 'a' + 'A');
    }
    return s;
}

bool valid_token_chars(const std::string & s, size_t max_len) {
    if (s.empty() || s.size() > max_len) return false;
    for (char c : s) {
        const bool ok = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
                        (c >= '0' && c <= '9') || c == '.' || c == '_' ||
                        c == '-';
        if (!ok) return false;
    }
    return true;
}

bool valid_quant_tag(const std::string & s) {
    if (s.empty() || s.size() > 32u) return false;
    for (char c : s) {
        const bool ok = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
                        (c >= '0' && c <= '9') || c == '.' || c == '_' ||
                        c == '-';
        if (!ok) return false;
    }
    return true;
}

bool contains_sorted(const std::vector<std::string> & v, const std::string & s) {
    return std::find(v.begin(), v.end(), s) != v.end();
}

bool ends_with(const std::string & s, const std::string & suffix) {
    return s.size() >= suffix.size() &&
           s.compare(s.size() - suffix.size(), suffix.size(), suffix) == 0;
}

bool mul_u64(uint64_t a, uint64_t b, uint64_t & out) {
    if (a != 0u && b > std::numeric_limits<uint64_t>::max() / a) return false;
    out = a * b;
    return true;
}

bool add_u64(uint64_t a, uint64_t b, uint64_t & out) {
    if (b > std::numeric_limits<uint64_t>::max() - a) return false;
    out = a + b;
    return true;
}

void sort_unique(std::vector<std::string> & v) {
    std::sort(v.begin(), v.end());
    v.erase(std::unique(v.begin(), v.end()), v.end());
}

// ---------------------------------------------------------------------------
// GGUF file_type -> quantization tag table (standard mapping)
// ---------------------------------------------------------------------------

const char * quant_from_file_type(int32_t code) noexcept {
    struct Entry {
        int32_t code;
        const char * name;
    };
    static const Entry kTable[] = {
        {0, "F32"},      {1, "F16"},      {2, "Q4_0"},    {3, "Q4_1"},
        {7, "Q8_0"},     {8, "Q5_0"},     {9, "Q5_1"},    {10, "Q2_K"},
        {11, "Q3_K_S"},  {12, "Q3_K_M"},  {13, "Q3_K_L"}, {14, "Q4_K_S"},
        {15, "Q4_K_M"},  {16, "Q5_K_S"},  {17, "Q5_K_M"}, {18, "Q6_K"},
        {19, "IQ2_XXS"}, {20, "IQ2_XS"},  {21, "Q2_K_S"}, {22, "IQ3_XS"},
        {23, "IQ3_XXS"}, {24, "IQ1_S"},   {25, "IQ4_NL"}, {26, "IQ3_S"},
        {27, "IQ3_M"},   {28, "IQ2_S"},   {29, "IQ2_M"},  {30, "IQ4_XS"},
        {31, "IQ1_M"},   {32, "BF16"},    {36, "TQ1_0"},  {37, "TQ2_0"},
        {38, "MXFP4_MOE"}, {39, "NVFP4"}, {40, "Q1_0"},
    };
    for (const Entry & e : kTable) {
        if (e.code == code) return e.name;
    }
    return nullptr;
}

const std::vector<std::string> & standard_quant_tags() {
    static const std::vector<std::string> kTags = {
        "BF16", "F16", "F32", "IQ1_M", "IQ1_S", "IQ2_M", "IQ2_S", "IQ2_XS",
        "IQ2_XXS", "IQ3_M", "IQ3_S", "IQ3_XS", "IQ3_XXS", "IQ4_NL", "IQ4_XS",
        "MXFP4_MOE", "NVFP4", "Q1_0", "Q2_K", "Q2_K_S", "Q3_K_L", "Q3_K_M",
        "Q3_K_S", "Q4_0", "Q4_1", "Q4_K_M", "Q4_K_S", "Q5_0", "Q5_1", "Q5_K_M",
        "Q5_K_S", "Q6_K", "Q8_0", "TQ1_0", "TQ2_0",
    };
    return kTags;
}

const std::vector<std::string> & standard_tokenizer_types() {
    static const std::vector<std::string> kTypes = {"bpe", "byte", "spm",
                                                    "wordpiece"};
    return kTypes;
}

const std::vector<std::string> & standard_template_families() {
    static const std::vector<std::string> kFamilies = {
        "chatml", "deepseek", "gemma", "llama2",
        "llama3", "mistral",  "phi",   "qwen",
    };
    return kFamilies;
}

bool template_family_known(const std::string & family) {
    return contains_sorted(standard_template_families(), family);
}

bool tokenizer_type_known(const std::string & type) {
    return contains_sorted(standard_tokenizer_types(), type);
}

// ---------------------------------------------------------------------------
// Self-contained SHA-256 (FIPS 180-4), lowercase hex
// ---------------------------------------------------------------------------

class Sha256 {
public:
    Sha256() { reset(); }

    void update(const uint8_t * data, size_t len) {
        if (data == nullptr || len == 0u) return;
        total_bytes_ += static_cast<uint64_t>(len);
        size_t offset = 0u;
        if (buffer_len_ > 0u) {
            const size_t need = 64u - buffer_len_;
            const size_t take = len < need ? len : need;
            std::memcpy(buffer_ + buffer_len_, data + offset, take);
            buffer_len_ += take;
            offset += take;
            if (buffer_len_ == 64u) {
                transform(buffer_);
                buffer_len_ = 0u;
            }
        }
        while (offset + 64u <= len) {
            transform(data + offset);
            offset += 64u;
        }
        if (offset < len) {
            const size_t rem = len - offset;
            std::memcpy(buffer_, data + offset, rem);
            buffer_len_ = rem;
        }
    }

    void final(uint8_t out[32]) {
        const uint64_t bit_len = total_bytes_ * 8u;
        buffer_[buffer_len_++] = 0x80u;
        if (buffer_len_ > 56u) {
            while (buffer_len_ < 64u) buffer_[buffer_len_++] = 0u;
            transform(buffer_);
            buffer_len_ = 0u;
        }
        while (buffer_len_ < 56u) buffer_[buffer_len_++] = 0u;
        uint8_t len_be[8];
        for (size_t i = 0u; i < 8u; ++i) {
            len_be[7u - i] =
                static_cast<uint8_t>((bit_len >> (8u * i)) & 0xffu);
        }
        std::memcpy(buffer_ + 56u, len_be, 8u);
        transform(buffer_);
        buffer_len_ = 0u;
        for (size_t i = 0u; i < 8u; ++i) {
            out[4u * i] = static_cast<uint8_t>((state_[i] >> 24u) & 0xffu);
            out[4u * i + 1u] =
                static_cast<uint8_t>((state_[i] >> 16u) & 0xffu);
            out[4u * i + 2u] =
                static_cast<uint8_t>((state_[i] >> 8u) & 0xffu);
            out[4u * i + 3u] = static_cast<uint8_t>(state_[i] & 0xffu);
        }
    }

private:
    static uint32_t rotr(uint32_t x, uint32_t n) noexcept {
        return (x >> n) | (x << (32u - n));
    }

    void reset() noexcept {
        state_[0] = 0x6a09e667u;
        state_[1] = 0xbb67ae85u;
        state_[2] = 0x3c6ef372u;
        state_[3] = 0xa54ff53au;
        state_[4] = 0x510e527fu;
        state_[5] = 0x9b05688cu;
        state_[6] = 0x1f83d9abu;
        state_[7] = 0x5be0cd19u;
        total_bytes_ = 0u;
        buffer_len_ = 0u;
        std::memset(buffer_, 0, sizeof(buffer_));
    }

    void transform(const uint8_t block[64]) noexcept {
        static const uint32_t k[64] = {
            0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u,
            0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
            0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u,
            0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
            0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu,
            0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
            0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u,
            0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
            0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u,
            0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
            0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u,
            0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
            0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u,
            0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
            0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u,
            0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u};
        uint32_t w[64];
        for (uint32_t i = 0u; i < 16u; ++i) {
            w[i] = (static_cast<uint32_t>(block[4u * i]) << 24u) |
                   (static_cast<uint32_t>(block[4u * i + 1u]) << 16u) |
                   (static_cast<uint32_t>(block[4u * i + 2u]) << 8u) |
                   static_cast<uint32_t>(block[4u * i + 3u]);
        }
        for (uint32_t i = 16u; i < 64u; ++i) {
            const uint32_t s0 =
                rotr(w[i - 15u], 7u) ^ rotr(w[i - 15u], 18u) ^
                (w[i - 15u] >> 3u);
            const uint32_t s1 =
                rotr(w[i - 2u], 17u) ^ rotr(w[i - 2u], 19u) ^
                (w[i - 2u] >> 10u);
            w[i] = w[i - 16u] + s0 + w[i - 7u] + s1;
        }
        uint32_t a = state_[0], b = state_[1], c = state_[2], d = state_[3];
        uint32_t e = state_[4], f = state_[5], g = state_[6], h = state_[7];
        for (uint32_t i = 0u; i < 64u; ++i) {
            const uint32_t s1 = rotr(e, 6u) ^ rotr(e, 11u) ^ rotr(e, 25u);
            const uint32_t ch = (e & f) ^ ((~e) & g);
            const uint32_t temp1 =
                h + s1 + ch + k[i] + w[i];
            const uint32_t s0 = rotr(a, 2u) ^ rotr(a, 13u) ^ rotr(a, 22u);
            const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t temp2 = s0 + maj;
            h = g;
            g = f;
            f = e;
            e = d + temp1;
            d = c;
            c = b;
            b = a;
            a = temp1 + temp2;
        }
        state_[0] += a;
        state_[1] += b;
        state_[2] += c;
        state_[3] += d;
        state_[4] += e;
        state_[5] += f;
        state_[6] += g;
        state_[7] += h;
    }

    uint32_t state_[8];
    uint64_t total_bytes_;
    size_t buffer_len_;
    uint8_t buffer_[64];
};

// ---------------------------------------------------------------------------
// Canonical JSON helpers
// ---------------------------------------------------------------------------

void json_escape_into(std::string & out, const std::string & s) {
    out.push_back('"');
    for (char c : s) {
        const unsigned char u = static_cast<unsigned char>(c);
        switch (c) {
        case '"': out += "\\\""; break;
        case '\\': out += "\\\\"; break;
        case '\b': out += "\\b"; break;
        case '\f': out += "\\f"; break;
        case '\n': out += "\\n"; break;
        case '\r': out += "\\r"; break;
        case '\t': out += "\\t"; break;
        default:
            if (u < 0x20u) {
                static const char * kHex = "0123456789abcdef";
                out += "\\u00";
                out.push_back(kHex[(u >> 4u) & 0x0fu]);
                out.push_back(kHex[u & 0x0fu]);
            } else {
                out.push_back(c);
            }
            break;
        }
    }
    out.push_back('"');
}

void json_kv_str(std::string & out, const char * key,
                 const std::string & value, bool first) {
    if (!first) out.push_back(',');
    json_escape_into(out, key);
    out.push_back(':');
    json_escape_into(out, value);
}

void json_kv_u64(std::string & out, const char * key, uint64_t value,
                 bool first) {
    if (!first) out.push_back(',');
    json_escape_into(out, key);
    out.push_back(':');
    out += std::to_string(value);
}

void json_kv_bool(std::string & out, const char * key, bool value, bool first) {
    if (!first) out.push_back(',');
    json_escape_into(out, key);
    out.push_back(':');
    out += value ? "true" : "false";
}

void json_kv_str_array(std::string & out, const char * key,
                       const std::vector<std::string> & values, bool first) {
    if (!first) out.push_back(',');
    json_escape_into(out, key);
    out += ":[";
    for (size_t i = 0u; i < values.size(); ++i) {
        if (i != 0u) out.push_back(',');
        json_escape_into(out, values[i]);
    }
    out.push_back(']');
}

// ---------------------------------------------------------------------------
// Built-in architecture plugin table
// ---------------------------------------------------------------------------

std::vector<ArchPlugin> builtin_plugins() {
    std::vector<ArchPlugin> out;

    ArchPlugin llama;
    llama.arch_name = "llama";
    llama.aliases = {"llama2", "llama3"};
    llama.loop_supported = true;
    llama.max_loops = 4u;
    llama.hop_supported = true;
    llama.max_hops = 4u;
    llama.kv_sharing = KvSharing::Shared;
    llama.final_pass_state_commit = true;
    llama.supported_tokenizers = {"spm", "bpe"};
    llama.supported_templates = {"llama2", "llama3", "chatml"};
    llama.supports_tools = true;
    out.push_back(llama);

    ArchPlugin qwen2;
    qwen2.arch_name = "qwen2";
    qwen2.aliases = {"qwen", "qwen2.5"};
    qwen2.loop_supported = true;
    qwen2.max_loops = 4u;
    qwen2.hop_supported = true;
    qwen2.max_hops = 4u;
    qwen2.kv_sharing = KvSharing::Shared;
    qwen2.final_pass_state_commit = true;
    qwen2.supported_tokenizers = {"bpe", "spm"};
    qwen2.supported_templates = {"qwen", "chatml"};
    qwen2.supports_tools = true;
    out.push_back(qwen2);

    ArchPlugin qwen3 = qwen2;
    qwen3.arch_name = "qwen3";
    qwen3.aliases = {"qwen35", "qwen3.5"};
    qwen3.supports_tools = true;
    qwen3.supports_reasoning = true;
    out.push_back(qwen3);

    ArchPlugin mistral;
    mistral.arch_name = "mistral";
    mistral.loop_supported = true;
    mistral.max_loops = 4u;
    mistral.hop_supported = true;
    mistral.max_hops = 4u;
    mistral.kv_sharing = KvSharing::Shared;
    mistral.final_pass_state_commit = true;
    mistral.supported_tokenizers = {"spm", "bpe"};
    mistral.supported_templates = {"mistral", "chatml"};
    mistral.supports_tools = true;
    out.push_back(mistral);

    ArchPlugin gemma;
    gemma.arch_name = "gemma";
    gemma.aliases = {"gemma2", "gemma3", "gemma4"};
    gemma.kv_sharing = KvSharing::Unknown;
    gemma.supported_tokenizers = {"spm"};
    gemma.supported_templates = {"gemma", "chatml"};
    out.push_back(gemma);

    ArchPlugin phi;
    phi.arch_name = "phi";
    phi.aliases = {"phi3", "phi4"};
    phi.kv_sharing = KvSharing::Shared;
    phi.final_pass_state_commit = true;
    phi.supported_tokenizers = {"spm", "bpe"};
    phi.supported_templates = {"phi", "chatml"};
    out.push_back(phi);

    ArchPlugin deepseek;
    deepseek.arch_name = "deepseek";
    deepseek.aliases = {"deepseek2"};
    deepseek.loop_supported = true;
    deepseek.max_loops = 4u;
    deepseek.hop_supported = true;
    deepseek.max_hops = 4u;
    deepseek.kv_sharing = KvSharing::Shared;
    deepseek.final_pass_state_commit = true;
    deepseek.supported_tokenizers = {"bpe"};
    deepseek.supported_templates = {"deepseek", "chatml"};
    deepseek.supports_tools = true;
    out.push_back(deepseek);

    ArchPlugin lfm2;
    lfm2.arch_name = "lfm2";
    lfm2.loop_supported = true;
    lfm2.max_loops = 4u;
    lfm2.hop_supported = true;
    lfm2.max_hops = 4u;
    lfm2.kv_sharing = KvSharing::Shared;
    lfm2.final_pass_state_commit = true;
    lfm2.supported_tokenizers = {"bpe", "spm"};
    lfm2.supported_templates = {"chatml"};
    out.push_back(lfm2);

    ArchPlugin mamba;
    mamba.arch_name = "mamba";
    mamba.aliases = {"mamba2"};
    mamba.kv_sharing = KvSharing::Unknown;
    mamba.supported_tokenizers = {"spm", "bpe"};
    mamba.supported_templates = {};
    out.push_back(mamba);

    ArchPlugin nemotron;
    nemotron.arch_name = "nemotron";
    nemotron.aliases = {"nemotron_h"};
    nemotron.loop_supported = true;
    nemotron.max_loops = 4u;
    nemotron.hop_supported = true;
    nemotron.max_hops = 4u;
    nemotron.kv_sharing = KvSharing::Shared;
    nemotron.final_pass_state_commit = true;
    nemotron.supported_tokenizers = {"spm", "bpe"};
    nemotron.supported_templates = {"chatml"};
    out.push_back(nemotron);

    return out;
}

// ---------------------------------------------------------------------------
// Byte descriptor parser (synthetic GGUF-like, metadata only)
// ---------------------------------------------------------------------------

struct Scalar {
    enum class Type : uint8_t { Uint, Int, Float, Bool, String };
    Type type = Type::Uint;
    uint64_t u = 0u;
    int64_t i = 0;
    double d = 0.0;
    bool b = false;
    std::string s;
};

struct KeySpec {
    bool recognized = false;
    bool skip_raw = false;
    bool expect_array = false;
};

bool scalar_key_recognized(const std::string & key) {
    if (key == "general.architecture" || key == "general.file_type" ||
        key == "general.quantization" ||
        key == "general.chat_template_family" ||
        key == "cyber.template_family" || key == "general.tokenizer_type" ||
        key == "tokenizer.ggml.model" || key == "general.rope_scaling" ||
        key == "general.tools" || key == "general.reasoning" ||
        key == "general.multimodal" || key == "cyber.tools" ||
        key == "cyber.reasoning" || key == "cyber.multimodal" ||
        key == "tokenizer.ggml.vocab_size") {
        return true;
    }
    static const char * kSuffixes[] = {
        ".block_count",         ".layer_count",
        ".embedding_length",    ".context_length",
        ".vocab_size",          ".attention.head_count",
        ".attention.head_count_kv", ".attention.key_length",
        ".attention.value_length", ".attention.sliding_window",
        ".rope.dimension_count", ".rope.freq_base",
        ".rope.scaling.type",   ".rope.scaling",
        ".expert_count",        ".expert_used_count",
        ".ssm.conv_kernel",     ".ssm.state_size",
        ".ssm.inner_size",      ".ssm.group_count",
        ".ssm.enabled",         ".moe.enabled",
        ".hybrid",              ".recurrent",
        ".loop.enabled",        ".loop.supported",
        ".hop.enabled",         ".hop.supported",
        ".kv.sharing",          ".quantization",
    };
    for (const char * suffix : kSuffixes) {
        if (ends_with(key, suffix)) return true;
    }
    return false;
}

KeySpec classify_key(const std::string & key) {
    KeySpec spec;
    if (key == "general.name" || key == "tokenizer.chat_template") {
        spec.recognized = true;
        spec.skip_raw = true;
        spec.expect_array = false;
        return spec;
    }
    if (key == "tokenizer.ggml.tokens" || key == "tokenizer.ggml.scores" ||
        key == "tokenizer.ggml.token_type" || key == "tokenizer.ggml.merges") {
        spec.recognized = true;
        spec.skip_raw = true;
        spec.expect_array = true;
        return spec;
    }
    if (scalar_key_recognized(key)) {
        spec.recognized = true;
        spec.skip_raw = false;
        spec.expect_array = false;
        return spec;
    }
    spec.recognized = false;
    spec.skip_raw = true;
    spec.expect_array = false;
    return spec;
}

class DescriptorParser {
public:
    DescriptorParser(const uint8_t * data, size_t size,
                     const OnboardingLimits & limits)
        : data_(data), size_(size), limits_(limits) {}

    ParseResult run() {
        ParseResult result;
        if (data_ == nullptr || size_ == 0u) {
            fail(Code::Truncated, "RED:truncated");
            return make_result(result);
        }
        if (size_ > limits_.max_descriptor_bytes) {
            fail(Code::LimitExceeded, code_reason(Code::LimitExceeded));
            return make_result(result);
        }
        if (size_ < 4u || std::memcmp(data_, "GGUF", 4u) != 0) {
            fail(Code::BadMagic, code_reason(Code::BadMagic));
            return make_result(result);
        }
        pos_ = 4u;

        uint32_t version = 0u;
        if (!read_u32(version)) return make_result(result);
        if (version != 2u && version != 3u) {
            fail(Code::UnsupportedVersion, code_reason(Code::UnsupportedVersion));
            return make_result(result);
        }
        uint64_t tensor_count = 0u;
        if (!read_u64(tensor_count)) return make_result(result);
        if (tensor_count != 0u) {
            fail(Code::MalformedMetadata, "RED:unsupported-tensor-table");
            return make_result(result);
        }
        uint64_t kv_count = 0u;
        if (!read_u64(kv_count)) return make_result(result);
        if (kv_count > limits_.max_kv_entries) {
            fail(Code::LimitExceeded, code_reason(Code::LimitExceeded));
            return make_result(result);
        }

        for (uint64_t idx = 0u; idx < kv_count; ++idx) {
            std::string key;
            if (!read_string(limits_.max_key_bytes, true, key)) {
                return make_result(result);
            }
            if (!seen_keys_.insert(key).second) {
                fail(Code::MalformedMetadata, "RED:duplicate-key");
                return make_result(result);
            }
            uint32_t type = 0u;
            if (!read_u32(type)) return make_result(result);
            if (type > 12u) {
                fail(Code::UnsupportedType, code_reason(Code::UnsupportedType));
                return make_result(result);
            }
            const KeySpec spec = classify_key(key);
            const bool is_array = (type == 9u);
            if (key == "general.name" || key == "tokenizer.chat_template") {
                if (type != 8u) {
                    fail(Code::MalformedMetadata,
                         code_reason(Code::MalformedMetadata));
                    return make_result(result);
                }
            }
            if (spec.expect_array) {
                if (!is_array) {
                    fail(Code::MalformedMetadata,
                         code_reason(Code::MalformedMetadata));
                    return make_result(result);
                }
                if (!skip_array(1u)) return make_result(result);
                ++kv_entries_;
                continue;
            }
            if (is_array) {
                if (spec.recognized && !spec.skip_raw) {
                    fail(Code::MalformedMetadata,
                         code_reason(Code::MalformedMetadata));
                    return make_result(result);
                }
                if (!skip_array(1u)) return make_result(result);
                ++kv_entries_;
                continue;
            }
            Scalar value;
            const uint32_t max_str =
                (spec.recognized && !spec.skip_raw)
                    ? limits_.max_string_bytes
                    : limits_.max_long_string_bytes;
            if (!read_scalar(type, max_str, value)) return make_result(result);
            if (spec.recognized && !spec.skip_raw) {
                scalars_.emplace(key, std::move(value));
            }
            ++kv_entries_;
        }

        if (pos_ != size_) {
            fail(Code::MalformedMetadata, "RED:trailing-bytes");
            return make_result(result);
        }
        if (!resolve_metadata(result)) return make_result(result);
        result.code = Code::Ok;
        result.reason = "OK";
        result.kv_entries = kv_entries_;
        return result;
    }

private:
    void fail(Code code, const std::string & reason) {
        if (failed_) return;
        failed_ = true;
        err_code_ = code;
        err_reason_ = reason;
    }

    ParseResult make_result(ParseResult result) const {
        if (failed_) {
            result.code = err_code_;
            result.reason = err_reason_;
        }
        return result;
    }

    bool remaining_at_least(size_t n) const {
        return n <= size_ - pos_;
    }

    bool read_u8(uint8_t & out) {
        if (!remaining_at_least(1u)) {
            fail(Code::Truncated, code_reason(Code::Truncated));
            return false;
        }
        out = data_[pos_++];
        return true;
    }

    bool read_u16(uint16_t & out) {
        if (!remaining_at_least(2u)) {
            fail(Code::Truncated, code_reason(Code::Truncated));
            return false;
        }
        out = static_cast<uint16_t>(data_[pos_]) |
              static_cast<uint16_t>(static_cast<uint16_t>(data_[pos_ + 1u])
                                    << 8u);
        pos_ += 2u;
        return true;
    }

    bool read_u32(uint32_t & out) {
        if (!remaining_at_least(4u)) {
            fail(Code::Truncated, code_reason(Code::Truncated));
            return false;
        }
        out = static_cast<uint32_t>(data_[pos_]) |
              (static_cast<uint32_t>(data_[pos_ + 1u]) << 8u) |
              (static_cast<uint32_t>(data_[pos_ + 2u]) << 16u) |
              (static_cast<uint32_t>(data_[pos_ + 3u]) << 24u);
        pos_ += 4u;
        return true;
    }

    bool read_u64(uint64_t & out) {
        if (!remaining_at_least(8u)) {
            fail(Code::Truncated, code_reason(Code::Truncated));
            return false;
        }
        uint64_t v = 0u;
        for (size_t i = 0u; i < 8u; ++i) {
            v |= static_cast<uint64_t>(data_[pos_ + i]) << (8u * i);
        }
        pos_ += 8u;
        out = v;
        return true;
    }

    bool read_string(size_t max_len, bool key_mode, std::string & out) {
        uint64_t len = 0u;
        if (!read_u64(len)) return false;
        if (len > max_len) {
            fail(Code::LimitExceeded, code_reason(Code::LimitExceeded));
            return false;
        }
        if (len > static_cast<uint64_t>(size_ - pos_)) {
            fail(Code::Truncated, code_reason(Code::Truncated));
            return false;
        }
        const size_t n = static_cast<size_t>(len);
        if (key_mode) {
            if (n == 0u) {
                fail(Code::MalformedMetadata, "RED:bad-key");
                return false;
            }
            for (size_t i = 0u; i < n; ++i) {
                const unsigned char c = data_[pos_ + i];
                if (c < 0x21u || c > 0x7eu) {
                    fail(Code::MalformedMetadata, "RED:bad-key");
                    return false;
                }
            }
        }
        out.assign(reinterpret_cast<const char *>(data_ + pos_), n);
        pos_ += n;
        return true;
    }

    bool skip_array(uint32_t depth) {
        if (depth > limits_.max_array_depth) {
            fail(Code::LimitExceeded, code_reason(Code::LimitExceeded));
            return false;
        }
        uint32_t elem_type = 0u;
        if (!read_u32(elem_type)) return false;
        if (elem_type > 12u || elem_type == 9u) {
            fail(Code::UnsupportedType, code_reason(Code::UnsupportedType));
            return false;
        }
        uint64_t count = 0u;
        if (!read_u64(count)) return false;
        if (count > limits_.max_array_elements) {
            fail(Code::LimitExceeded, code_reason(Code::LimitExceeded));
            return false;
        }
        size_t fixed = 0u;
        switch (elem_type) {
        case 0u:
        case 1u:
        case 7u: fixed = 1u; break;
        case 2u:
        case 3u: fixed = 2u; break;
        case 4u:
        case 5u:
        case 6u: fixed = 4u; break;
        case 8u: fixed = 0u; break;
        case 10u:
        case 11u:
        case 12u: fixed = 8u; break;
        default:
            fail(Code::UnsupportedType, code_reason(Code::UnsupportedType));
            return false;
        }
        if (fixed != 0u) {
            const size_t remaining = size_ - pos_;
            if (count > static_cast<uint64_t>(remaining / fixed)) {
                fail(Code::Truncated, code_reason(Code::Truncated));
                return false;
            }
            pos_ += static_cast<size_t>(count) * fixed;
            return true;
        }
        for (uint64_t i = 0u; i < count; ++i) {
            std::string tmp;
            if (!read_string(limits_.max_long_string_bytes, false, tmp)) {
                return false;
            }
        }
        return true;
    }

    bool read_scalar(uint32_t type, size_t max_str, Scalar & out) {
        switch (type) {
        case 0u: {
            uint8_t v = 0u;
            if (!read_u8(v)) return false;
            out.type = Scalar::Type::Uint;
            out.u = v;
            return true;
        }
        case 1u: {
            uint8_t v = 0u;
            if (!read_u8(v)) return false;
            out.type = Scalar::Type::Int;
            out.i = static_cast<int8_t>(v);
            return true;
        }
        case 2u: {
            uint16_t v = 0u;
            if (!read_u16(v)) return false;
            out.type = Scalar::Type::Uint;
            out.u = v;
            return true;
        }
        case 3u: {
            uint16_t v = 0u;
            if (!read_u16(v)) return false;
            out.type = Scalar::Type::Int;
            out.i = static_cast<int16_t>(v);
            return true;
        }
        case 4u: {
            uint32_t v = 0u;
            if (!read_u32(v)) return false;
            out.type = Scalar::Type::Uint;
            out.u = v;
            return true;
        }
        case 5u: {
            uint32_t v = 0u;
            if (!read_u32(v)) return false;
            out.type = Scalar::Type::Int;
            out.i = static_cast<int32_t>(v);
            return true;
        }
        case 6u: {
            uint32_t bits = 0u;
            if (!read_u32(bits)) return false;
            float f = 0.0f;
            std::memcpy(&f, &bits, sizeof(f));
            out.type = Scalar::Type::Float;
            out.d = static_cast<double>(f);
            return true;
        }
        case 7u: {
            uint8_t v = 0u;
            if (!read_u8(v)) return false;
            if (v > 1u) {
                fail(Code::MalformedMetadata, "RED:bad-bool");
                return false;
            }
            out.type = Scalar::Type::Bool;
            out.b = (v != 0u);
            return true;
        }
        case 8u: {
            std::string s;
            if (!read_string(max_str, false, s)) return false;
            out.type = Scalar::Type::String;
            out.s = std::move(s);
            return true;
        }
        case 10u: {
            uint64_t v = 0u;
            if (!read_u64(v)) return false;
            out.type = Scalar::Type::Uint;
            out.u = v;
            return true;
        }
        case 11u: {
            uint64_t bits = 0u;
            if (!read_u64(bits)) return false;
            int64_t v = 0;
            std::memcpy(&v, &bits, sizeof(v));
            out.type = Scalar::Type::Int;
            out.i = v;
            return true;
        }
        case 12u: {
            uint64_t bits = 0u;
            if (!read_u64(bits)) return false;
            double d = 0.0;
            std::memcpy(&d, &bits, sizeof(d));
            out.type = Scalar::Type::Float;
            out.d = d;
            return true;
        }
        default:
            fail(Code::UnsupportedType, code_reason(Code::UnsupportedType));
            return false;
        }
    }

    const Scalar * find_scalar(const std::string & key) const {
        auto it = scalars_.find(key);
        if (it == scalars_.end()) return nullptr;
        return &it->second;
    }

    bool get_u32(const std::string & key, std::optional<uint32_t> & out) {
        const Scalar * s = find_scalar(key);
        if (s == nullptr) {
            out = std::nullopt;
            return true;
        }
        uint64_t v = 0u;
        if (s->type == Scalar::Type::Uint) {
            v = s->u;
        } else if (s->type == Scalar::Type::Int) {
            if (s->i < 0) {
                fail(Code::MalformedMetadata,
                     code_reason(Code::MalformedMetadata));
                return false;
            }
            v = static_cast<uint64_t>(s->i);
        } else {
            fail(Code::MalformedMetadata, code_reason(Code::MalformedMetadata));
            return false;
        }
        if (v > std::numeric_limits<uint32_t>::max()) {
            fail(Code::Overflow, code_reason(Code::Overflow));
            return false;
        }
        out = static_cast<uint32_t>(v);
        return true;
    }

    bool get_i32(const std::string & key, std::optional<int32_t> & out) {
        const Scalar * s = find_scalar(key);
        if (s == nullptr) {
            out = std::nullopt;
            return true;
        }
        int64_t v = 0;
        if (s->type == Scalar::Type::Int) {
            v = s->i;
        } else if (s->type == Scalar::Type::Uint) {
            if (s->u > static_cast<uint64_t>(
                           std::numeric_limits<int32_t>::max())) {
                fail(Code::Overflow, code_reason(Code::Overflow));
                return false;
            }
            v = static_cast<int64_t>(s->u);
        } else {
            fail(Code::MalformedMetadata, code_reason(Code::MalformedMetadata));
            return false;
        }
        if (v < std::numeric_limits<int32_t>::min() ||
            v > std::numeric_limits<int32_t>::max()) {
            fail(Code::Overflow, code_reason(Code::Overflow));
            return false;
        }
        out = static_cast<int32_t>(v);
        return true;
    }

    bool get_bool(const std::string & key, std::optional<bool> & out) {
        const Scalar * s = find_scalar(key);
        if (s == nullptr) {
            out = std::nullopt;
            return true;
        }
        if (s->type != Scalar::Type::Bool) {
            fail(Code::MalformedMetadata, code_reason(Code::MalformedMetadata));
            return false;
        }
        out = s->b;
        return true;
    }

    bool get_double(const std::string & key, std::optional<double> & out) {
        const Scalar * s = find_scalar(key);
        if (s == nullptr) {
            out = std::nullopt;
            return true;
        }
        double v = 0.0;
        if (s->type == Scalar::Type::Float) {
            v = s->d;
        } else if (s->type == Scalar::Type::Uint) {
            v = static_cast<double>(s->u);
        } else if (s->type == Scalar::Type::Int) {
            v = static_cast<double>(s->i);
        } else {
            fail(Code::MalformedMetadata, code_reason(Code::MalformedMetadata));
            return false;
        }
        if (!std::isfinite(v)) {
            fail(Code::MalformedMetadata, code_reason(Code::MalformedMetadata));
            return false;
        }
        out = v;
        return true;
    }

    bool get_string(const std::string & key, std::optional<std::string> & out) {
        const Scalar * s = find_scalar(key);
        if (s == nullptr) {
            out = std::nullopt;
            return true;
        }
        if (s->type != Scalar::Type::String) {
            fail(Code::MalformedMetadata, code_reason(Code::MalformedMetadata));
            return false;
        }
        out = s->s;
        return true;
    }

    bool resolve_metadata(ParseResult & result) {
        ModelMetadata & m = result.metadata;

        std::optional<std::string> arch_opt;
        if (!get_string("general.architecture", arch_opt)) return false;
        if (arch_opt) m.architecture = *arch_opt;

        std::optional<std::string> s_opt;
        if (!get_string("general.quantization", s_opt)) return false;
        const std::string arch_prefix =
            m.architecture.empty() ? std::string() : m.architecture + ".";
        if (!s_opt && !m.architecture.empty()) {
            if (!get_string(arch_prefix + "quantization", s_opt)) return false;
        }
        if (s_opt) m.quantization = *s_opt;

        std::optional<int32_t> i32_opt;
        if (!get_i32("general.file_type", i32_opt)) return false;
        m.file_type = i32_opt;

        if (!get_string("general.tokenizer_type", s_opt)) return false;
        if (!s_opt) {
            if (!get_string("tokenizer.ggml.model", s_opt)) return false;
        }
        if (s_opt) m.tokenizer_type = *s_opt;

        if (!get_string("general.chat_template_family", s_opt)) return false;
        if (!s_opt) {
            if (!get_string("cyber.template_family", s_opt)) return false;
        }
        if (s_opt) m.template_family = *s_opt;

        if (!m.architecture.empty()) {
            if (!get_string(arch_prefix + "rope.scaling.type", s_opt)) {
                return false;
            }
            if (!s_opt) {
                if (!get_string(arch_prefix + "rope.scaling", s_opt)) {
                    return false;
                }
            }
        }
        if (!s_opt) {
            if (!get_string("general.rope_scaling", s_opt)) return false;
        }
        if (s_opt) m.rope_scaling = *s_opt;

        if (!m.architecture.empty()) {
            std::optional<std::string> kv_opt;
            if (!get_string(arch_prefix + "kv.sharing", kv_opt)) return false;
            if (kv_opt) m.kv_sharing_hint = *kv_opt;
        }

        // Geometry.
        std::optional<uint32_t> u_opt;
        if (!m.architecture.empty()) {
            if (!get_u32(arch_prefix + "block_count", u_opt)) return false;
            if (!u_opt) {
                if (!get_u32(arch_prefix + "layer_count", u_opt)) return false;
            }
            m.n_layers = u_opt;

            if (!get_u32(arch_prefix + "embedding_length", u_opt)) return false;
            m.n_embd = u_opt;

            if (!get_u32(arch_prefix + "context_length", u_opt)) return false;
            m.context_length = u_opt;

            if (!get_u32(arch_prefix + "attention.head_count", u_opt)) {
                return false;
            }
            m.n_heads = u_opt;

            if (!get_u32(arch_prefix + "attention.head_count_kv", u_opt)) {
                return false;
            }
            m.n_kv_heads = u_opt;

            if (!get_u32(arch_prefix + "attention.key_length", u_opt)) {
                return false;
            }
            m.head_dim = u_opt;

            // Validated/typed but not required; value_length is ignored.
            if (!get_u32(arch_prefix + "attention.value_length", u_opt)) {
                return false;
            }
            if (!get_u32(arch_prefix + "attention.sliding_window", u_opt)) {
                return false;
            }
            m.sliding_window = u_opt;

            if (!get_u32(arch_prefix + "rope.dimension_count", u_opt)) {
                return false;
            }
            m.rope_dim = u_opt;

            if (!get_u32(arch_prefix + "vocab_size", u_opt)) return false;
            if (!u_opt) {
                if (!get_u32("tokenizer.ggml.vocab_size", u_opt)) return false;
            }
            m.vocab_size = u_opt;

            if (!get_u32(arch_prefix + "expert_count", u_opt)) return false;
            m.n_experts = u_opt;
            if (!get_u32(arch_prefix + "expert_used_count", u_opt)) {
                return false;
            }
            m.n_experts_used = u_opt;

            if (!get_u32(arch_prefix + "ssm.conv_kernel", u_opt)) return false;
            m.ssm_conv_kernel = u_opt;
            if (!get_u32(arch_prefix + "ssm.state_size", u_opt)) return false;
            m.ssm_state_size = u_opt;
            if (!get_u32(arch_prefix + "ssm.inner_size", u_opt)) return false;
            m.ssm_inner_size = u_opt;
            if (!get_u32(arch_prefix + "ssm.group_count", u_opt)) return false;
            m.ssm_group_count = u_opt;
        } else {
            if (!get_u32("tokenizer.ggml.vocab_size", u_opt)) return false;
            m.vocab_size = u_opt;
        }

        std::optional<double> d_opt;
        if (!m.architecture.empty()) {
            if (!get_double(arch_prefix + "rope.freq_base", d_opt)) {
                return false;
            }
            m.rope_freq_base = d_opt;
        }

        // Flags / hints.
        std::optional<bool> b_opt;
        if (!m.architecture.empty()) {
            auto read_bool = [&](const char * suffix, bool & target) -> bool {
                std::optional<bool> val;
                if (!get_bool(arch_prefix + suffix, val)) return false;
                if (val) target = *val;
                return true;
            };
            if (!read_bool("moe.enabled", m.is_moe)) return false;
            if (!read_bool("ssm.enabled", m.is_ssm)) return false;
            if (!read_bool("recurrent", m.is_recurrent)) return false;
            if (!read_bool("hybrid", m.is_hybrid)) return false;
            if (!read_bool("loop.enabled", m.loop_hint)) return false;
            if (!read_bool("loop.supported", m.loop_hint)) return false;
            if (!read_bool("hop.enabled", m.hop_hint)) return false;
            if (!read_bool("hop.supported", m.hop_hint)) return false;
        }
        if (!get_bool("general.tools", b_opt)) return false;
        if (b_opt) m.supports_tools = *b_opt;
        if (!get_bool("cyber.tools", b_opt)) return false;
        if (b_opt) m.supports_tools = *b_opt;
        if (!get_bool("general.reasoning", b_opt)) return false;
        if (b_opt) m.supports_reasoning = *b_opt;
        if (!get_bool("cyber.reasoning", b_opt)) return false;
        if (b_opt) m.supports_reasoning = *b_opt;
        if (!get_bool("general.multimodal", b_opt)) return false;
        if (b_opt) m.supports_multimodal = *b_opt;
        if (!get_bool("cyber.multimodal", b_opt)) return false;
        if (b_opt) m.supports_multimodal = *b_opt;

        return true;
    }

    const uint8_t * data_;
    size_t size_;
    OnboardingLimits limits_;
    size_t pos_ = 0u;
    bool failed_ = false;
    Code err_code_ = Code::Ok;
    std::string err_reason_ = "OK";
    uint32_t kv_entries_ = 0u;
    std::set<std::string> seen_keys_;
    std::map<std::string, Scalar> scalars_;
};

} // namespace

// ---------------------------------------------------------------------------
// Public status / token helpers
// ---------------------------------------------------------------------------

const char * code_name(Code code) noexcept {
    switch (code) {
    case Code::Ok: return "ok";
    case Code::InvalidArgument: return "invalid-argument";
    case Code::InvalidRequest: return "invalid-request";
    case Code::BadMagic: return "bad-magic";
    case Code::UnsupportedVersion: return "unsupported-version";
    case Code::Truncated: return "truncated";
    case Code::MalformedMetadata: return "malformed-metadata";
    case Code::UnsupportedType: return "unsupported-type";
    case Code::LimitExceeded: return "limit-exceeded";
    case Code::Overflow: return "overflow";
    case Code::InvalidGeometry: return "invalid-geometry";
    case Code::QuantizationMismatch: return "quantization-mismatch";
    case Code::InvalidPlugin: return "invalid-plugin";
    case Code::DuplicatePlugin: return "duplicate-plugin";
    case Code::InvalidLoopWindow: return "invalid-loop-window";
    case Code::InvalidBudget: return "invalid-resource-budget";
    case Code::InsufficientMemory: return "insufficient-memory";
    case Code::TamperedReceipt: return "tampered-receipt";
    case Code::AmbiguousInput: return "ambiguous-input";
    case Code::InsufficientMetadata: return "insufficient-metadata";
    case Code::GenericFallbackDisabled: return "generic-fallback-disabled";
    case Code::UnsupportedQuantization: return "unsupported-quantization";
    case Code::UnsupportedTokenizer: return "unsupported-tokenizer";
    case Code::UnsupportedTemplate: return "unsupported-template";
    case Code::UnsupportedRopeScaling: return "unsupported-rope-scaling";
    case Code::UnsupportedContext: return "unsupported-context";
    case Code::UnsupportedCapability: return "unsupported-capability";
    case Code::UnsupportedLoop: return "unsupported-loop";
    case Code::LoopLimitExceeded: return "loop-limit-exceeded";
    case Code::LoopWindowInsufficient: return "loop-window-insufficient";
    case Code::UnsupportedHop: return "unsupported-hop";
    case Code::HopLimitExceeded: return "hop-limit-exceeded";
    case Code::HopWindowInsufficient: return "hop-window-insufficient";
    case Code::KvPolicyUnsupported: return "kv-policy-unsupported";
    case Code::StateCommitIncompatible: return "state-commit-incompatible";
    case Code::ResourceBudgetUnknown: return "resource-budget-unknown";
    case Code::WeightsUnknown: return "weights-size-unknown";
    }
    return "invalid-argument";
}

const char * code_reason(Code code) noexcept {
    if (code == Code::Ok) return "OK";
    if (code_is_red(code)) {
        switch (code) {
        case Code::InvalidArgument: return "RED:invalid-argument";
        case Code::InvalidRequest: return "RED:invalid-request";
        case Code::BadMagic: return "RED:bad-magic";
        case Code::UnsupportedVersion: return "RED:unsupported-version";
        case Code::Truncated: return "RED:truncated";
        case Code::MalformedMetadata: return "RED:malformed-metadata";
        case Code::UnsupportedType: return "RED:unsupported-type";
        case Code::LimitExceeded: return "RED:limit-exceeded";
        case Code::Overflow: return "RED:overflow";
        case Code::InvalidGeometry: return "RED:invalid-geometry";
        case Code::QuantizationMismatch: return "RED:quantization-mismatch";
        case Code::InvalidPlugin: return "RED:invalid-plugin";
        case Code::DuplicatePlugin: return "RED:duplicate-plugin";
        case Code::InvalidLoopWindow: return "RED:invalid-loop-window";
        case Code::InvalidBudget: return "RED:invalid-resource-budget";
        case Code::InsufficientMemory: return "RED:insufficient-memory";
        case Code::TamperedReceipt: return "RED:tampered-receipt";
        case Code::AmbiguousInput: return "RED:ambiguous-input";
        default: break;
        }
    }
    switch (code) {
    case Code::InsufficientMetadata: return "NODATA:insufficient-metadata";
    case Code::GenericFallbackDisabled: return "NODATA:generic-fallback-disabled";
    case Code::UnsupportedQuantization: return "NODATA:unsupported-quantization";
    case Code::UnsupportedTokenizer: return "NODATA:unsupported-tokenizer";
    case Code::UnsupportedTemplate: return "NODATA:unsupported-template";
    case Code::UnsupportedRopeScaling: return "NODATA:unsupported-rope-scaling";
    case Code::UnsupportedContext: return "NODATA:unsupported-context";
    case Code::UnsupportedCapability: return "NODATA:unsupported-capability";
    case Code::UnsupportedLoop: return "NODATA:unsupported-loop";
    case Code::LoopLimitExceeded: return "NODATA:loop-limit-exceeded";
    case Code::LoopWindowInsufficient: return "NODATA:loop-window-insufficient";
    case Code::UnsupportedHop: return "NODATA:unsupported-hop";
    case Code::HopLimitExceeded: return "NODATA:hop-limit-exceeded";
    case Code::HopWindowInsufficient: return "NODATA:hop-window-insufficient";
    case Code::KvPolicyUnsupported: return "NODATA:kv-policy-unsupported";
    case Code::StateCommitIncompatible: return "NODATA:state-commit-incompatible";
    case Code::ResourceBudgetUnknown: return "NODATA:resource-budget-unknown";
    case Code::WeightsUnknown: return "NODATA:weights-size-unknown";
    default: break;
    }
    return "NODATA:unsupported-capability";
}

bool code_is_red(Code code) noexcept {
    const int32_t v = static_cast<int32_t>(code);
    return v <= -1 && v >= -18;
}

bool code_is_nodata(Code code) noexcept {
    const int32_t v = static_cast<int32_t>(code);
    return v <= -30 && v >= -47;
}

const char * kv_sharing_name(KvSharing sharing) noexcept {
    switch (sharing) {
    case KvSharing::Unknown: return "unknown";
    case KvSharing::Shared: return "shared";
    case KvSharing::Separate: return "separate";
    case KvSharing::Hybrid: return "hybrid";
    }
    return "unknown";
}

KvSharing kv_sharing_from_name(const std::string & name) noexcept {
    const std::string n = lower_ascii(trim_ascii(name));
    if (n == "shared") return KvSharing::Shared;
    if (n == "separate" || n == "unshared") return KvSharing::Separate;
    if (n == "hybrid") return KvSharing::Hybrid;
    return KvSharing::Unknown;
}

bool validate_limits(const OnboardingLimits & limits,
                     std::string * reason) noexcept {
    auto fail = [&](const char * why) {
        if (reason != nullptr) *reason = std::string("RED:") + why;
        return false;
    };
    if (limits.max_descriptor_bytes == 0u ||
        limits.max_descriptor_bytes > (256ULL << 20)) {
        return fail("invalid-limits");
    }
    if (limits.max_kv_entries == 0u || limits.max_kv_entries > 65536u) {
        return fail("invalid-limits");
    }
    if (limits.max_key_bytes == 0u || limits.max_key_bytes > 4096u) {
        return fail("invalid-limits");
    }
    if (limits.max_string_bytes == 0u || limits.max_string_bytes > (1ULL << 20)) {
        return fail("invalid-limits");
    }
    if (limits.max_long_string_bytes < limits.max_string_bytes ||
        limits.max_long_string_bytes > (16ULL << 20)) {
        return fail("invalid-limits");
    }
    if (limits.max_array_elements == 0u ||
        limits.max_array_elements > (1ULL << 20)) {
        return fail("invalid-limits");
    }
    if (limits.max_array_depth == 0u || limits.max_array_depth > 8u) {
        return fail("invalid-limits");
    }
    if (limits.max_loop_windows == 0u || limits.max_loop_windows > 64u) {
        return fail("invalid-limits");
    }
    if (limits.max_arch_token_bytes == 0u ||
        limits.max_arch_token_bytes > 256u) {
        return fail("invalid-limits");
    }
    return true;
}

bool validate_plugin(const ArchPlugin & plugin, std::string * reason) noexcept {
    auto fail = [&](const char * why) {
        if (reason != nullptr) *reason = std::string("RED:") + why;
        return false;
    };
    if (!valid_token_chars(plugin.arch_name, 64u)) return fail("invalid-plugin");
    for (const std::string & alias : plugin.aliases) {
        if (!valid_token_chars(alias, 64u)) return fail("invalid-plugin");
    }
    const uint8_t kv_raw = static_cast<uint8_t>(plugin.kv_sharing);
    if (kv_raw > static_cast<uint8_t>(KvSharing::Hybrid)) {
        return fail("invalid-plugin");
    }
    if (plugin.max_loops < 1u || plugin.max_loops > kMaxLoops) {
        return fail("invalid-plugin");
    }
    if (!plugin.loop_supported && plugin.max_loops != 1u) {
        return fail("invalid-plugin");
    }
    if (plugin.max_hops < 1u || plugin.max_hops > kMaxHops) {
        return fail("invalid-plugin");
    }
    if (!plugin.hop_supported && plugin.max_hops != 1u) {
        return fail("invalid-plugin");
    }
    if (plugin.hop_supported && !plugin.loop_supported) {
        return fail("invalid-plugin");
    }
    if (plugin.loop_end_bp <= plugin.loop_begin_bp ||
        plugin.loop_end_bp > 10000u) {
        return fail("invalid-plugin");
    }
    for (const std::string & q : plugin.supported_quantizations) {
        if (!valid_quant_tag(q)) return fail("invalid-plugin");
    }
    for (const std::string & t : plugin.supported_tokenizers) {
        if (!valid_token_chars(t, 32u) || !tokenizer_type_known(t)) {
            return fail("invalid-plugin");
        }
    }
    for (const std::string & t : plugin.supported_templates) {
        if (!valid_token_chars(t, 32u) || !template_family_known(t)) {
            return fail("invalid-plugin");
        }
    }
    return true;
}

// ---------------------------------------------------------------------------
// Registry
// ---------------------------------------------------------------------------

OnboardingRegistry::OnboardingRegistry(bool include_builtins) {
    if (!include_builtins) return;
    for (const ArchPlugin & raw : builtin_plugins()) {
        std::string err;
        const bool ok = register_plugin(raw, &err);
        if (ok) {
            builtin_[raw.arch_name] = true;
        }
    }
}

const OnboardingRegistry & OnboardingRegistry::builtin() {
    static const OnboardingRegistry instance(true);
    return instance;
}

bool OnboardingRegistry::register_plugin(const ArchPlugin & plugin,
                                         std::string * reason) {
    ArchPlugin p = plugin;
    p.arch_name = lower_ascii(trim_ascii(p.arch_name));
    for (std::string & alias : p.aliases) {
        alias = lower_ascii(trim_ascii(alias));
    }
    for (std::string & q : p.supported_quantizations) {
        q = upper_ascii(trim_ascii(q));
    }
    for (std::string & t : p.supported_tokenizers) {
        t = lower_ascii(trim_ascii(t));
    }
    for (std::string & t : p.supported_templates) {
        t = lower_ascii(trim_ascii(t));
    }

    std::string err;
    if (!validate_plugin(p, &err)) {
        if (reason != nullptr) *reason = err;
        return false;
    }
    auto clash = [&](const std::string & name) {
        return plugins_.find(name) != plugins_.end() ||
               alias_to_name_.find(name) != alias_to_name_.end();
    };
    if (clash(p.arch_name)) {
        if (reason != nullptr) *reason = "RED:duplicate-plugin";
        return false;
    }
    const std::set<std::string> aliases(p.aliases.begin(), p.aliases.end());
    if (aliases.size() != p.aliases.size()) {
        if (reason != nullptr) *reason = "RED:invalid-plugin";
        return false;
    }
    for (const std::string & alias : p.aliases) {
        if (alias == p.arch_name || clash(alias)) {
            if (reason != nullptr) *reason = "RED:duplicate-plugin";
            return false;
        }
    }
    plugins_[p.arch_name] = p;
    alias_to_name_[p.arch_name] = p.arch_name;
    for (const std::string & alias : p.aliases) {
        alias_to_name_[alias] = p.arch_name;
    }
    builtin_[p.arch_name] = false;
    return true;
}

const ArchPlugin * OnboardingRegistry::find_plugin(
        const std::string & arch) const {
    const std::string key = lower_ascii(trim_ascii(arch));
    auto alias_it = alias_to_name_.find(key);
    if (alias_it == alias_to_name_.end()) return nullptr;
    auto it = plugins_.find(alias_it->second);
    if (it == plugins_.end()) return nullptr;
    return &it->second;
}

bool OnboardingRegistry::has_plugin(const std::string & arch) const {
    return find_plugin(arch) != nullptr;
}

bool OnboardingRegistry::is_builtin(const std::string & arch) const {
    const std::string key = lower_ascii(trim_ascii(arch));
    auto alias_it = alias_to_name_.find(key);
    if (alias_it == alias_to_name_.end()) return false;
    auto it = builtin_.find(alias_it->second);
    if (it == builtin_.end()) return false;
    return it->second;
}

std::vector<std::string> OnboardingRegistry::list_architectures() const {
    std::vector<std::string> out;
    out.reserve(plugins_.size());
    for (const auto & kv : plugins_) out.push_back(kv.first);
    return out;
}

// ---------------------------------------------------------------------------
// Parser public entry points
// ---------------------------------------------------------------------------

ParseResult parse_descriptor_bytes(const uint8_t * data, size_t size,
                                   const OnboardingLimits & limits) {
    ParseResult failed;
    std::string why;
    if (!validate_limits(limits, &why)) {
        failed.code = Code::InvalidArgument;
        failed.reason = why;
        return failed;
    }
    DescriptorParser parser(data, size, limits);
    return parser.run();
}

ParseResult parse_descriptor_bytes(const std::vector<uint8_t> & data,
                                   const OnboardingLimits & limits) {
    return parse_descriptor_bytes(data.empty() ? nullptr : data.data(),
                                  data.size(), limits);
}

// ---------------------------------------------------------------------------
// Canonical JSON / SHA-256 / verification
// ---------------------------------------------------------------------------

std::string sha256_hex(const void * data, size_t len) {
    Sha256 h;
    h.update(static_cast<const uint8_t *>(data), len);
    uint8_t digest[32];
    h.final(digest);
    static const char * kHex = "0123456789abcdef";
    std::string out;
    out.resize(64u);
    for (size_t i = 0u; i < 32u; ++i) {
        out[2u * i] = kHex[(digest[i] >> 4u) & 0x0fu];
        out[2u * i + 1u] = kHex[digest[i] & 0x0fu];
    }
    return out;
}

std::string sha256_hex(const std::string & data) {
    return sha256_hex(data.data(), data.size());
}

std::string canonical_json_for(const OnboardReceipt & r) {
    std::string out;
    out.reserve(2048u);
    out.push_back('{');
    bool first = true;
    json_kv_str(out, "schema", "cyber_llama.model_onboarding.v1", first);
    first = false;
    json_kv_u64(out, "code", static_cast<uint64_t>(
                                   static_cast<int64_t>(r.code)),
                first);
    json_kv_str(out, "reason", r.reason, false);
    json_kv_bool(out, "ok", r.ok(), false);
    json_kv_str(out, "stage", r.stage, false);
    json_kv_str(out, "architecture", r.architecture, false);
    json_kv_str(out, "resolved_arch", r.resolved_arch, false);
    json_kv_bool(out, "known_arch", r.known_arch, false);
    json_kv_bool(out, "custom_plugin", r.custom_plugin, false);
    json_kv_bool(out, "generic_fallback", r.generic_fallback, false);
    json_kv_bool(out, "metadata_validated", r.metadata_validated, false);
    json_kv_u64(out, "n_layers", r.n_layers, false);
    json_kv_u64(out, "n_embd", r.n_embd, false);
    json_kv_u64(out, "n_heads", r.n_heads, false);
    json_kv_u64(out, "n_kv_heads", r.n_kv_heads, false);
    json_kv_u64(out, "head_dim", r.head_dim, false);
    json_kv_u64(out, "context_length", r.context_length, false);
    json_kv_u64(out, "vocab_size", r.vocab_size, false);
    json_kv_str(out, "quantization", r.quantization, false);
    json_kv_str(out, "rope_scaling", r.rope_scaling, false);
    json_kv_bool(out, "is_ssm", r.is_ssm, false);
    json_kv_bool(out, "is_recurrent", r.is_recurrent, false);
    json_kv_bool(out, "is_hybrid", r.is_hybrid, false);
    json_kv_bool(out, "is_moe", r.is_moe, false);
    json_kv_u64(out, "n_experts", r.n_experts, false);
    json_kv_u64(out, "n_experts_used", r.n_experts_used, false);
    json_kv_str(out, "kv_sharing", r.kv_sharing, false);
    json_kv_bool(out, "loop_supported", r.loop_supported, false);
    json_kv_u64(out, "max_loops", r.max_loops, false);
    json_kv_u64(out, "effective_loops", r.effective_loops, false);
    json_kv_bool(out, "hop_supported", r.hop_supported, false);
    json_kv_u64(out, "max_hops", r.max_hops, false);
    json_kv_u64(out, "effective_hops", r.effective_hops, false);
    json_kv_u64(out, "loopable_layers", r.loopable_layers, false);
    json_kv_u64(out, "loop_begin", r.loop_begin, false);
    json_kv_u64(out, "loop_end", r.loop_end, false);
    json_kv_u64(out, "effective_context", r.effective_context, false);
    json_kv_bool(out, "tools_supported", r.tools_supported, false);
    json_kv_bool(out, "reasoning_supported", r.reasoning_supported, false);
    json_kv_bool(out, "multimodal_supported", r.multimodal_supported, false);
    json_kv_bool(out, "compatibility_checked", r.compatibility_checked, false);
    json_kv_bool(out, "tokenizer_compatible", r.tokenizer_compatible, false);
    json_kv_str(out, "tokenizer_type", r.tokenizer_type, false);
    json_kv_bool(out, "template_compatible", r.template_compatible, false);
    json_kv_bool(out, "template_fallback", r.template_fallback, false);
    json_kv_str(out, "template_family", r.template_family, false);
    json_kv_bool(out, "resource_checked", r.resource_checked, false);
    json_kv_bool(out, "resource_feasible", r.resource_feasible, false);
    json_kv_u64(out, "vram_free_bytes", r.vram_free_bytes, false);
    json_kv_u64(out, "weights_bytes", r.weights_bytes, false);
    json_kv_u64(out, "kv_per_token_bytes", r.kv_per_token_bytes, false);
    json_kv_u64(out, "kv_required_bytes", r.kv_required_bytes, false);
    json_kv_u64(out, "total_required_bytes", r.total_required_bytes, false);
    json_kv_bool(out, "hop_feasible", r.hop_feasible, false);
    json_kv_u64(out, "hop_kv_ratio_permille", r.hop_kv_ratio_permille, false);
    json_kv_str_array(out, "known_capabilities", r.known_capabilities, false);
    json_kv_str_array(out, "missing_capabilities", r.missing_capabilities,
                      false);
    json_kv_str_array(out, "limitations", r.limitations, false);
    out.push_back('}');
    return out;
}

bool verify_receipt(const OnboardReceipt & receipt, std::string * reason) {
    const std::string recomputed = canonical_json_for(receipt);
    if (recomputed != receipt.canonical_json) {
        if (reason != nullptr) *reason = "RED:tampered-receipt";
        return false;
    }
    const std::string digest = sha256_hex(recomputed);
    if (digest != receipt.sha256) {
        if (reason != nullptr) *reason = "RED:tampered-receipt";
        return false;
    }
    return true;
}

// ---------------------------------------------------------------------------
// Receipt finalization (capability lists + canonical JSON + digest)
// ---------------------------------------------------------------------------

namespace {

void finalize_receipt(OnboardReceipt & r) {
    std::vector<std::string> known;
    std::vector<std::string> missing;
    std::vector<std::string> limits;

    if (r.metadata_validated) {
        known.push_back("geometry");
        if (!r.quantization.empty()) {
            known.push_back("quantization:" + r.quantization);
        }
        if (!r.rope_scaling.empty()) {
            known.push_back("rope:" + r.rope_scaling);
        }
        if (r.effective_context > 0u) {
            known.push_back("context:" + std::to_string(r.effective_context));
        }
        if (r.tokenizer_compatible && !r.tokenizer_type.empty()) {
            known.push_back("tokenizer:" + r.tokenizer_type);
        }
        if (r.template_compatible && !r.template_family.empty()) {
            known.push_back("template:" + r.template_family);
        }
        if (r.loop_supported) {
            known.push_back("loop:max=" + std::to_string(r.max_loops));
        } else {
            missing.push_back("loop");
            limits.push_back("NODATA:loop-not-negotiated");
        }
        if (r.hop_supported) {
            known.push_back("hop:max=" + std::to_string(r.max_hops));
        } else {
            missing.push_back("hop");
            limits.push_back("NODATA:hop-not-negotiated");
        }
        if (r.kv_sharing == "shared") {
            known.push_back("kv-sharing:shared");
        } else {
            missing.push_back("kv-sharing:shared");
        }
        if (r.is_moe) {
            known.push_back("moe");
            if (r.n_experts_used == 0u) {
                limits.push_back("NODATA:expert-used-count-unknown");
            }
        }
        if (r.is_ssm) known.push_back("ssm");
        if (r.is_recurrent) known.push_back("recurrent");
        if (r.is_hybrid) known.push_back("hybrid");
        if (r.tools_supported) {
            known.push_back("tools");
        } else {
            missing.push_back("tools");
        }
        if (r.reasoning_supported) {
            known.push_back("reasoning");
        } else {
            missing.push_back("reasoning");
        }
        if (r.multimodal_supported) known.push_back("multimodal");
        if (r.template_fallback) {
            missing.push_back("template:explicit");
            limits.push_back("NODATA:template-generic-fallback");
        }
        if (r.generic_fallback) {
            limits.push_back("NODATA:generic-fallback");
        }
        if (r.hop_feasible && r.effective_hops > 1u) {
            known.push_back("hop-plan");
        }
        if (r.resource_feasible) {
            known.push_back("resource-plan");
        } else {
            missing.push_back("resource-plan");
        }
        if (!r.resource_checked) {
            limits.push_back("NODATA:resource-plan-unchecked");
        }
    }

    sort_unique(known);
    sort_unique(missing);
    sort_unique(limits);
    r.known_capabilities = std::move(known);
    r.missing_capabilities = std::move(missing);
    r.limitations = std::move(limits);
    r.canonical_json = canonical_json_for(r);
    r.sha256 = sha256_hex(r.canonical_json);
}

bool metadata_is_default(const ModelMetadata & m) {
    return m.architecture.empty() && m.model_name.empty() &&
           !m.n_layers.has_value() && !m.n_embd.has_value() &&
           !m.n_heads.has_value() && !m.n_kv_heads.has_value() &&
           !m.head_dim.has_value() && !m.context_length.has_value() &&
           !m.vocab_size.has_value() && m.quantization.empty() &&
           !m.file_type.has_value() && m.tokenizer_type.empty() &&
           !m.rope_dim.has_value() && !m.rope_freq_base.has_value() &&
           m.rope_scaling.empty() && !m.sliding_window.has_value() &&
           !m.is_ssm && !m.is_recurrent && !m.is_hybrid && !m.is_moe &&
           !m.n_experts.has_value() && !m.n_experts_used.has_value() &&
           !m.ssm_state_size.has_value() && !m.ssm_conv_kernel.has_value() &&
           !m.ssm_inner_size.has_value() && !m.ssm_group_count.has_value() &&
           !m.loop_hint && !m.hop_hint && m.loop_windows.empty() &&
           m.kv_sharing_hint.empty() && m.template_family.empty() &&
           !m.byte_fallback && !m.supports_tools &&
           !m.supports_reasoning && !m.supports_multimodal;
}

Code validate_metadata(ModelMetadata & m, const OnboardingLimits & limits,
                       OnboardReceipt & r, std::string & reason) {
    // Architecture.
    m.architecture = lower_ascii(trim_ascii(m.architecture));
    if (m.architecture.empty()) {
        reason = "NODATA:missing-architecture";
        return Code::InsufficientMetadata;
    }
    if (!valid_token_chars(m.architecture, limits.max_arch_token_bytes)) {
        reason = code_reason(Code::MalformedMetadata);
        return Code::MalformedMetadata;
    }

    // Tokenizer hint is critical for adapter onboarding.
    m.tokenizer_type = lower_ascii(trim_ascii(m.tokenizer_type));
    if (m.tokenizer_type == "llama") m.tokenizer_type = "spm";
    if (m.tokenizer_type == "gpt2") m.tokenizer_type = "bpe";
    if (m.tokenizer_type.empty()) {
        reason = "NODATA:missing-tokenizer-type";
        return Code::InsufficientMetadata;
    }
    if (!valid_token_chars(m.tokenizer_type, 32u)) {
        reason = code_reason(Code::MalformedMetadata);
        return Code::MalformedMetadata;
    }

    // Critical geometry presence (typed absence, never zero).
    if (!m.n_layers.has_value()) {
        reason = "NODATA:missing-n-layers";
        return Code::InsufficientMetadata;
    }
    if (!m.n_embd.has_value()) {
        reason = "NODATA:missing-n-embd";
        return Code::InsufficientMetadata;
    }
    if (!m.n_heads.has_value()) {
        reason = "NODATA:missing-n-heads";
        return Code::InsufficientMetadata;
    }
    if (!m.n_kv_heads.has_value()) {
        reason = "NODATA:missing-n-kv-heads";
        return Code::InsufficientMetadata;
    }
    if (!m.context_length.has_value()) {
        reason = "NODATA:missing-context-length";
        return Code::InsufficientMetadata;
    }
    if (!m.vocab_size.has_value()) {
        reason = "NODATA:missing-vocab-size";
        return Code::InsufficientMetadata;
    }

    // Quantization: explicit tag and/or file_type.
    std::string quant = upper_ascii(trim_ascii(m.quantization));
    const char * mapped = m.file_type.has_value()
                                  ? quant_from_file_type(*m.file_type)
                                  : nullptr;
    if (quant.empty()) {
        if (!m.file_type.has_value()) {
            reason = "NODATA:missing-quantization";
            return Code::InsufficientMetadata;
        }
        if (mapped == nullptr) {
            reason = code_reason(Code::UnsupportedQuantization);
            return Code::UnsupportedQuantization;
        }
        quant = mapped;
    } else if (!valid_quant_tag(quant)) {
        reason = code_reason(Code::MalformedMetadata);
        return Code::MalformedMetadata;
    } else if (mapped != nullptr && quant != mapped) {
        reason = code_reason(Code::QuantizationMismatch);
        return Code::QuantizationMismatch;
    }
    m.quantization = quant;

    const uint32_t n_layers = *m.n_layers;
    const uint32_t n_embd = *m.n_embd;
    const uint32_t n_heads = *m.n_heads;
    const uint32_t n_kv_heads = *m.n_kv_heads;
    const uint32_t context_length = *m.context_length;
    const uint32_t vocab_size = *m.vocab_size;

    if (n_layers == 0u || n_embd == 0u || n_heads == 0u || n_kv_heads == 0u ||
        context_length == 0u || vocab_size == 0u) {
        reason = code_reason(Code::InvalidGeometry);
        return Code::InvalidGeometry;
    }
    if (n_layers > kMaxLayers || n_embd > kMaxEmbd || n_heads > kMaxHeads ||
        context_length > kMaxContext || vocab_size > kMaxVocab) {
        reason = code_reason(Code::LimitExceeded);
        return Code::LimitExceeded;
    }
    if (n_kv_heads > n_heads || (n_embd % n_heads) != 0u) {
        reason = code_reason(Code::InvalidGeometry);
        return Code::InvalidGeometry;
    }
    const uint32_t derived_head_dim = n_embd / n_heads;
    if (derived_head_dim == 0u) {
        reason = code_reason(Code::InvalidGeometry);
        return Code::InvalidGeometry;
    }
    if (m.head_dim.has_value() && *m.head_dim != derived_head_dim) {
        reason = code_reason(Code::InvalidGeometry);
        return Code::InvalidGeometry;
    }
    m.head_dim = derived_head_dim;

    if (m.rope_dim.has_value() &&
        (*m.rope_dim == 0u || *m.rope_dim > derived_head_dim)) {
        reason = code_reason(Code::InvalidGeometry);
        return Code::InvalidGeometry;
    }
    if (m.rope_freq_base.has_value() &&
        (!std::isfinite(*m.rope_freq_base) || *m.rope_freq_base <= 0.0)) {
        reason = code_reason(Code::InvalidGeometry);
        return Code::InvalidGeometry;
    }
    if (m.sliding_window.has_value() &&
        (*m.sliding_window == 0u || *m.sliding_window > context_length)) {
        reason = code_reason(Code::InvalidGeometry);
        return Code::InvalidGeometry;
    }

    m.rope_scaling = lower_ascii(trim_ascii(m.rope_scaling));
    if (m.rope_scaling.empty()) m.rope_scaling = "none";
    if (m.rope_scaling != "none" && m.rope_scaling != "linear" &&
        m.rope_scaling != "yarn" && m.rope_scaling != "dynamic") {
        reason = code_reason(Code::UnsupportedRopeScaling);
        return Code::UnsupportedRopeScaling;
    }

    m.template_family = lower_ascii(trim_ascii(m.template_family));
    if (!m.template_family.empty() &&
        !valid_token_chars(m.template_family, 32u)) {
        reason = code_reason(Code::MalformedMetadata);
        return Code::MalformedMetadata;
    }

    m.kv_sharing_hint = lower_ascii(trim_ascii(m.kv_sharing_hint));
    if (!m.kv_sharing_hint.empty() && m.kv_sharing_hint != "unknown" &&
        m.kv_sharing_hint != "shared" && m.kv_sharing_hint != "separate" &&
        m.kv_sharing_hint != "unshared" && m.kv_sharing_hint != "hybrid") {
        reason = code_reason(Code::MalformedMetadata);
        return Code::MalformedMetadata;
    }

    // MoE.
    if (m.n_experts.has_value()) {
        if (*m.n_experts == 0u) {
            reason = code_reason(Code::InvalidGeometry);
            return Code::InvalidGeometry;
        }
        if (*m.n_experts > kMaxExperts) {
            reason = code_reason(Code::LimitExceeded);
            return Code::LimitExceeded;
        }
        m.is_moe = true;
    }
    if (m.is_moe && !m.n_experts.has_value()) {
        reason = "NODATA:missing-expert-count";
        return Code::InsufficientMetadata;
    }
    if (m.n_experts_used.has_value()) {
        if (!m.n_experts.has_value() || *m.n_experts_used == 0u ||
            *m.n_experts_used > *m.n_experts) {
            reason = code_reason(Code::InvalidGeometry);
            return Code::InvalidGeometry;
        }
    }

    // SSM fields: presence implies SSM; validate nonzero bounds.
    if (m.ssm_state_size.has_value() || m.ssm_conv_kernel.has_value() ||
        m.ssm_inner_size.has_value() || m.ssm_group_count.has_value()) {
        m.is_ssm = true;
    }
    auto check_ssm = [&](const std::optional<uint32_t> & v,
                         const char * label) -> bool {
        if (!v.has_value()) return true;
        if (*v == 0u || *v > kMaxEmbd) {
            reason = (*v == 0u) ? code_reason(Code::InvalidGeometry)
                                : std::string("RED:") + label + "-limit";
            return false;
        }
        return true;
    };
    if (!check_ssm(m.ssm_state_size, "ssm-state-size") ||
        !check_ssm(m.ssm_conv_kernel, "ssm-conv-kernel") ||
        !check_ssm(m.ssm_inner_size, "ssm-inner-size") ||
        !check_ssm(m.ssm_group_count, "ssm-group-count")) {
        const Code c = (reason == code_reason(Code::InvalidGeometry))
                               ? Code::InvalidGeometry
                               : Code::LimitExceeded;
        return c;
    }

    // Loop windows (advisory metadata, validated strictly).
    if (!m.loop_windows.empty()) {
        if (m.loop_windows.size() > limits.max_loop_windows) {
            reason = code_reason(Code::LimitExceeded);
            return Code::LimitExceeded;
        }
        for (size_t i = 0u; i < m.loop_windows.size(); ++i) {
            const LayerRange & w = m.loop_windows[i];
            if (w.begin >= w.end || w.end > n_layers) {
                reason = code_reason(Code::InvalidLoopWindow);
                return Code::InvalidLoopWindow;
            }
            if (i > 0u && w.begin != m.loop_windows[i - 1u].end) {
                reason = code_reason(Code::InvalidLoopWindow);
                return Code::InvalidLoopWindow;
            }
        }
    }

    // Populate validated receipt facts.
    r.architecture = m.architecture;
    r.n_layers = n_layers;
    r.n_embd = n_embd;
    r.n_heads = n_heads;
    r.n_kv_heads = n_kv_heads;
    r.head_dim = *m.head_dim;
    r.context_length = context_length;
    r.vocab_size = vocab_size;
    r.quantization = m.quantization;
    r.rope_scaling = m.rope_scaling;
    r.is_ssm = m.is_ssm;
    r.is_recurrent = m.is_recurrent;
    r.is_hybrid = m.is_hybrid;
    r.is_moe = m.is_moe;
    r.n_experts = m.n_experts.has_value() ? *m.n_experts : 0u;
    r.n_experts_used =
        m.n_experts_used.has_value() ? *m.n_experts_used : 0u;
    r.tokenizer_type = m.tokenizer_type;
    r.metadata_validated = true;
    return Code::Ok;
}

bool metadata_flag(const ModelMetadata & m) {
    return !metadata_is_default(m);
}

} // namespace

// ---------------------------------------------------------------------------
// Pipeline
// ---------------------------------------------------------------------------

OnboardReceipt onboard(const OnboardInput & input,
                       const CapabilityRequest & request,
                       const ResourceBudget & budget,
                       const OnboardingRegistry & registry,
                       const OnboardOptions & options) {
    OnboardReceipt r;

    auto finish_fail = [&](Code code, const std::string & reason,
                           const char * stage) {
        r.code = code;
        r.reason = reason;
        r.stage = stage;
        finalize_receipt(r);
        return r;
    };

    // Input validation.
    std::string lim_reason;
    if (!validate_limits(options.limits, &lim_reason)) {
        return finish_fail(Code::InvalidArgument, lim_reason, "input");
    }
    if (request.requested_loops < 1u || request.requested_loops > kMaxLoops ||
        request.requested_hops < 1u || request.requested_hops > kMaxHops) {
        return finish_fail(Code::InvalidRequest,
                           code_reason(Code::InvalidRequest), "input");
    }

    ModelMetadata meta;
    if (input.source == OnboardInput::Source::Structured) {
        meta = input.metadata;
    } else if (input.source == OnboardInput::Source::DescriptorBytes) {
        if (metadata_flag(input.metadata)) {
            return finish_fail(Code::AmbiguousInput,
                               code_reason(Code::AmbiguousInput), "input");
        }
        if (input.descriptor_bytes.size() > options.limits.max_descriptor_bytes) {
            r.stage = "probe";
            r.code = Code::LimitExceeded;
            r.reason = code_reason(Code::LimitExceeded);
            finalize_receipt(r);
            return r;
        }
        ParseResult parsed = parse_descriptor_bytes(
                input.descriptor_bytes.empty()
                        ? nullptr
                        : input.descriptor_bytes.data(),
                input.descriptor_bytes.size(), options.limits);
        if (parsed.code != Code::Ok) {
            r.stage = "probe";
            r.code = parsed.code;
            r.reason = parsed.reason;
            finalize_receipt(r);
            return r;
        }
        meta = std::move(parsed.metadata);
    } else {
        return finish_fail(Code::InvalidArgument,
                           code_reason(Code::InvalidArgument), "input");
    }

    // Validate metadata.
    std::string validate_reason;
    const Code vcode =
            validate_metadata(meta, options.limits, r, validate_reason);
    if (vcode != Code::Ok) {
        r.code = vcode;
        r.reason = validate_reason;
        r.stage = "validate";
        finalize_receipt(r);
        return r;
    }

    // Resolve plugin or honor the conservative generic fallback.
    const ArchPlugin * plugin = registry.find_plugin(meta.architecture);
    ArchPlugin effective;
    if (plugin != nullptr) {
        effective = *plugin;
        r.known_arch = true;
        r.resolved_arch = effective.arch_name;
        r.custom_plugin = !registry.is_builtin(effective.arch_name);
    } else {
        if (!options.allow_generic_fallback) {
            return finish_fail(Code::GenericFallbackDisabled,
                               code_reason(Code::GenericFallbackDisabled),
                               "descriptor");
        }
        effective.arch_name = "generic-fallback";
        effective.loop_supported = false;
        effective.max_loops = 1u;
        effective.hop_supported = false;
        effective.max_hops = 1u;
        effective.kv_sharing = KvSharing::Unknown;
        effective.final_pass_state_commit = false;
        effective.loop_begin_bp = 2500u;
        effective.loop_end_bp = 7500u;
        r.known_arch = false;
        r.resolved_arch = "generic-fallback";
        r.custom_plugin = false;
        r.generic_fallback = true;
    }

    r.loop_supported = effective.loop_supported;
    r.max_loops = effective.max_loops;
    r.hop_supported = effective.hop_supported;
    r.max_hops = effective.max_hops;
    r.kv_sharing = kv_sharing_name(effective.kv_sharing);

    const std::vector<std::string> & q_allowed =
            effective.supported_quantizations.empty()
                    ? standard_quant_tags()
                    : effective.supported_quantizations;
    if (!contains_sorted(q_allowed, r.quantization)) {
        return finish_fail(Code::UnsupportedQuantization,
                           code_reason(Code::UnsupportedQuantization),
                           "descriptor");
    }

    if (effective.loop_supported || effective.hop_supported) {
        if (!meta.loop_windows.empty()) {
            r.loop_begin = meta.loop_windows.front().begin;
            r.loop_end = meta.loop_windows.back().end;
            uint32_t total = 0u;
            for (const LayerRange & w : meta.loop_windows) {
                total += w.length();
            }
            r.loopable_layers = total;
        } else if (r.n_layers > 0u) {
            uint64_t begin =
                    (static_cast<uint64_t>(r.n_layers) *
                     effective.loop_begin_bp) /
                    10000u;
            uint64_t end =
                    (static_cast<uint64_t>(r.n_layers) *
                             effective.loop_end_bp +
                     9999u) /
                    10000u;
            if (end > r.n_layers) end = r.n_layers;
            if (begin >= end) {
                begin = 0u;
                end = r.n_layers;
            }
            r.loop_begin = static_cast<uint32_t>(begin);
            r.loop_end = static_cast<uint32_t>(end);
            r.loopable_layers = r.loop_end - r.loop_begin;
        }
    }

    // Adapter / template / tokenizer compatibility.
    r.compatibility_checked = true;
    const std::vector<std::string> & tok_allowed =
            effective.supported_tokenizers.empty()
                    ? standard_tokenizer_types()
                    : effective.supported_tokenizers;
    if (!contains_sorted(tok_allowed, meta.tokenizer_type)) {
        return finish_fail(Code::UnsupportedTokenizer,
                           code_reason(Code::UnsupportedTokenizer),
                           "compatibility");
    }
    r.tokenizer_compatible = true;

    const std::vector<std::string> & tpl_allowed =
            effective.supported_templates.empty()
                    ? standard_template_families()
                    : effective.supported_templates;
    if (meta.template_family.empty() || meta.template_family == "generic") {
        r.template_family = "generic";
        r.template_fallback = true;
        r.template_compatible = true;
    } else {
        if (!template_family_known(meta.template_family) ||
            !contains_sorted(tpl_allowed, meta.template_family)) {
            return finish_fail(Code::UnsupportedTemplate,
                               code_reason(Code::UnsupportedTemplate),
                               "compatibility");
        }
        r.template_family = meta.template_family;
        r.template_fallback = false;
        r.template_compatible = true;
    }

    r.tools_supported = meta.supports_tools || effective.supports_tools;
    r.reasoning_supported =
            meta.supports_reasoning || effective.supports_reasoning;
    r.multimodal_supported = meta.supports_multimodal;

    // Capability negotiation.
    if (request.required_context > r.context_length) {
        return finish_fail(Code::UnsupportedContext,
                           code_reason(Code::UnsupportedContext), "negotiate");
    }
    r.effective_context = request.required_context == 0u
                                  ? r.context_length
                                  : request.required_context;

    if (!request.required_quantization.empty()) {
        const std::string rq =
                upper_ascii(trim_ascii(request.required_quantization));
        if (!valid_quant_tag(rq) || rq != r.quantization) {
            return finish_fail(Code::UnsupportedQuantization,
                               code_reason(Code::UnsupportedQuantization),
                               "negotiate");
        }
    }

    const bool recurrent_state =
            r.is_ssm || r.is_recurrent || r.is_hybrid;
    auto state_commit_ok = [&]() {
        return !recurrent_state || effective.final_pass_state_commit;
    };

    if (request.requested_loops > 1u) {
        if (!r.loop_supported) {
            return finish_fail(Code::UnsupportedLoop,
                               code_reason(Code::UnsupportedLoop),
                               "negotiate");
        }
        if (request.requested_loops > r.max_loops) {
            return finish_fail(Code::LoopLimitExceeded,
                               code_reason(Code::LoopLimitExceeded),
                               "negotiate");
        }
        if (effective.kv_sharing != KvSharing::Shared) {
            return finish_fail(Code::KvPolicyUnsupported,
                               code_reason(Code::KvPolicyUnsupported),
                               "negotiate");
        }
        if (r.loopable_layers == 0u) {
            return finish_fail(Code::LoopWindowInsufficient,
                               code_reason(Code::LoopWindowInsufficient),
                               "negotiate");
        }
        if (!state_commit_ok()) {
            return finish_fail(Code::StateCommitIncompatible,
                               code_reason(Code::StateCommitIncompatible),
                               "negotiate");
        }
    }
    if (request.requested_hops > 1u) {
        if (!r.hop_supported) {
            return finish_fail(Code::UnsupportedHop,
                               code_reason(Code::UnsupportedHop),
                               "negotiate");
        }
        if (request.requested_hops > r.max_hops) {
            return finish_fail(Code::HopLimitExceeded,
                               code_reason(Code::HopLimitExceeded),
                               "negotiate");
        }
        if (r.loopable_layers < request.requested_hops) {
            return finish_fail(Code::HopWindowInsufficient,
                               code_reason(Code::HopWindowInsufficient),
                               "negotiate");
        }
        if (effective.kv_sharing != KvSharing::Shared) {
            return finish_fail(Code::KvPolicyUnsupported,
                               code_reason(Code::KvPolicyUnsupported),
                               "negotiate");
        }
        if (!state_commit_ok()) {
            return finish_fail(Code::StateCommitIncompatible,
                               code_reason(Code::StateCommitIncompatible),
                               "negotiate");
        }
    }
    if (request.require_kv_shared &&
        effective.kv_sharing != KvSharing::Shared) {
        return finish_fail(Code::KvPolicyUnsupported,
                           "NODATA:kv-sharing-unavailable", "negotiate");
    }
    if (request.require_tools && !r.tools_supported) {
        return finish_fail(Code::UnsupportedCapability,
                           "NODATA:tools-unavailable", "negotiate");
    }
    if (request.require_reasoning && !r.reasoning_supported) {
        return finish_fail(Code::UnsupportedCapability,
                           "NODATA:reasoning-unavailable", "negotiate");
    }
    r.effective_loops = request.requested_loops;
    r.effective_hops = request.requested_hops;
    r.hop_kv_ratio_permille = 1000u;

    // Resource / hop feasibility.
    if (!options.require_resource_plan) {
        r.resource_checked = false;
        r.resource_feasible = false;
        r.hop_feasible = false;
    } else {
        r.resource_checked = true;
        if (budget.kv_element_bits != 4u && budget.kv_element_bits != 8u &&
            budget.kv_element_bits != 16u && budget.kv_element_bits != 32u) {
            return finish_fail(Code::InvalidBudget,
                               code_reason(Code::InvalidBudget), "resource");
        }
        if (!budget.known) {
            return finish_fail(Code::ResourceBudgetUnknown,
                               code_reason(Code::ResourceBudgetUnknown),
                               "resource");
        }
        if (!budget.weights_known) {
            return finish_fail(Code::WeightsUnknown,
                               code_reason(Code::WeightsUnknown), "resource");
        }
        uint64_t elems = 0u;
        if (!mul_u64(r.n_layers, r.n_kv_heads, elems) ||
            !mul_u64(elems, r.head_dim, elems) ||
            !mul_u64(elems, budget.kv_element_bits, elems)) {
            return finish_fail(Code::Overflow, code_reason(Code::Overflow),
                               "resource");
        }
        uint64_t kv_per_token = 0u;
        if (!add_u64(elems, 7u, elems)) {
            return finish_fail(Code::Overflow, code_reason(Code::Overflow),
                               "resource");
        }
        kv_per_token = elems / 8u;

        uint64_t kv_required = 0u;
        if (!mul_u64(kv_per_token, r.effective_context, kv_required)) {
            return finish_fail(Code::Overflow, code_reason(Code::Overflow),
                               "resource");
        }
        uint64_t total = 0u;
        if (!add_u64(budget.weights_bytes, kv_required, total) ||
            !add_u64(total, budget.reserved_other_bytes, total)) {
            return finish_fail(Code::Overflow, code_reason(Code::Overflow),
                               "resource");
        }
        r.vram_free_bytes = budget.vram_free_bytes;
        r.weights_bytes = budget.weights_bytes;
        r.kv_per_token_bytes = kv_per_token;
        r.kv_required_bytes = kv_required;
        r.total_required_bytes = total;
        if (total > budget.vram_free_bytes) {
            return finish_fail(Code::InsufficientMemory,
                               code_reason(Code::InsufficientMemory),
                               "resource");
        }
        r.resource_feasible = true;
        r.hop_feasible = true;
    }

    r.code = Code::Ok;
    r.reason = "OK";
    r.stage = "complete";
    finalize_receipt(r);
    return r;
}

OnboardReceipt onboard_metadata(const ModelMetadata & metadata,
                                const CapabilityRequest & request,
                                const ResourceBudget & budget,
                                const OnboardingRegistry & registry,
                                const OnboardOptions & options) {
    OnboardInput input;
    input.source = OnboardInput::Source::Structured;
    input.metadata = metadata;
    return onboard(input, request, budget, registry, options);
}

OnboardReceipt onboard_bytes(const std::vector<uint8_t> & bytes,
                             const CapabilityRequest & request,
                             const ResourceBudget & budget,
                             const OnboardingRegistry & registry,
                             const OnboardOptions & options,
                             const OnboardingLimits & limits) {
    OnboardInput input;
    input.source = OnboardInput::Source::DescriptorBytes;
    input.descriptor_bytes = bytes;
    OnboardOptions effective = options;
    effective.limits = limits;
    return onboard(input, request, budget, registry, effective);
}

} // namespace onboarding
} // namespace cyber_llama
