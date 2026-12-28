// Standalone C++17 unit tests for cyber_llama::onboarding (R254).
// Zero external test framework dependencies; links only src/cyber/model_onboarding.cpp.
//
// SYNTHETIC ONLY: every architecture, geometry, tokenizer/template hint,
// resource budget and serialized descriptor below is a scripted test fixture.
// This is NOT a real model file, NOT a live loader/server run, and NOT
// evidence of real model/device behavior.
//
// Run standalone:
//   g++ -std=c++17 -O2 -Wall -Wextra -Werror -Iinclude
//       tests/cyber/test_model_onboarding.cpp src/cyber/model_onboarding.cpp
//       -o /tmp/opencode/r254/test_model_onboarding

#include "cyber_llama/model_onboarding.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string>
#include <utility>
#include <vector>

namespace {

using namespace cyber_llama::onboarding;

struct TestRunner {
    int passed = 0;
    int failed = 0;

    void check(bool cond, const char * expr, const char * file, int line,
               const std::string & msg = "") {
        if (cond) {
            ++passed;
        } else {
            ++failed;
            std::fprintf(stderr, "  [FAIL] %s:%d: %s%s%s\n", file, line, expr,
                         msg.empty() ? "" : " -- ", msg.c_str());
        }
    }
};

TestRunner g_tr;

#define CHECK(expr) g_tr.check((expr), #expr, __FILE__, __LINE__)
#define CHECK_MSG(expr, msg) \
    g_tr.check((expr), #expr, __FILE__, __LINE__, (msg))

bool contains(const std::string & text, const std::string & needle) {
    return text.find(needle) != std::string::npos;
}

bool has_value(const std::vector<std::string> & v, const std::string & s) {
    for (const std::string & item : v) {
        if (item == s) return true;
    }
    return false;
}

// ---------------------------------------------------------------------------
// Synthetic fixtures
// ---------------------------------------------------------------------------

ModelMetadata base_metadata(const std::string & arch) {
    ModelMetadata m;
    m.architecture = arch;
    m.model_name = "synthetic-model";
    m.n_layers = 8u;
    m.n_embd = 64u;
    m.n_heads = 4u;
    m.n_kv_heads = 2u;
    m.head_dim = 16u;
    m.context_length = 256u;
    m.vocab_size = 32000u;
    m.quantization = "Q4_K_M";
    m.file_type = 15;
    m.tokenizer_type = "spm";
    m.template_family = "chatml";
    m.rope_dim = 16u;
    m.rope_freq_base = 10000.0;
    m.rope_scaling = "none";
    m.supports_tools = true;
    return m;
}

ResourceBudget sufficient_budget() {
    ResourceBudget b;
    b.known = true;
    b.vram_free_bytes = 1ULL << 20;
    b.vram_total_bytes = 2ULL << 20;
    b.weights_known = true;
    b.weights_bytes = 4096u;
    b.reserved_other_bytes = 0u;
    b.kv_element_bits = 16u;
    return b;
}

ArchPlugin make_acme_plugin() {
    ArchPlugin p;
    p.arch_name = "acme-newwave";
    p.aliases = {"acme-newwave-v1"};
    p.loop_supported = true;
    p.max_loops = 4u;
    p.hop_supported = true;
    p.max_hops = 4u;
    p.kv_sharing = KvSharing::Shared;
    p.final_pass_state_commit = true;
    p.loop_begin_bp = 2500u;
    p.loop_end_bp = 7500u;
    p.supported_quantizations = {"Q4_K_M"};
    p.supported_tokenizers = {"spm"};
    p.supported_templates = {"chatml"};
    return p;
}

// Minimal synthetic GGUF-like metadata-only descriptor builder.
struct GgufBuilder {
    std::vector<uint8_t> bytes;
    uint64_t kv_count = 0u;
    uint32_t version = 3u;
    uint64_t tensor_count = 0u;

    GgufBuilder() {
        bytes.push_back('G');
        bytes.push_back('G');
        bytes.push_back('U');
        bytes.push_back('F');
        put_u32(version);
        put_u64(tensor_count);
        put_u64(0u); // patched by finish()
    }

    void put_u32(uint32_t v) {
        bytes.push_back(static_cast<uint8_t>(v & 0xffu));
        bytes.push_back(static_cast<uint8_t>((v >> 8u) & 0xffu));
        bytes.push_back(static_cast<uint8_t>((v >> 16u) & 0xffu));
        bytes.push_back(static_cast<uint8_t>((v >> 24u) & 0xffu));
    }

    void put_u64(uint64_t v) {
        for (int i = 0; i < 8; ++i) {
            bytes.push_back(static_cast<uint8_t>((v >> (8 * i)) & 0xffu));
        }
    }

    void put_str(const std::string & s) {
        put_u64(static_cast<uint64_t>(s.size()));
        bytes.insert(bytes.end(), s.begin(), s.end());
    }

    void add_key(const std::string & key, uint32_t type) {
        put_str(key);
        put_u32(type);
        ++kv_count;
    }

    void add_u32(const std::string & key, uint32_t v) {
        add_key(key, 4u);
        put_u32(v);
    }

    void add_u64(const std::string & key, uint64_t v) {
        add_key(key, 10u);
        put_u64(v);
    }

    void add_bool(const std::string & key, bool v) {
        add_key(key, 7u);
        bytes.push_back(v ? 1u : 0u);
    }

    void add_string(const std::string & key, const std::string & v) {
        add_key(key, 8u);
        put_str(v);
    }

    void add_f32(const std::string & key, float v) {
        add_key(key, 6u);
        uint32_t bits = 0u;
        std::memcpy(&bits, &v, sizeof(bits));
        put_u32(bits);
    }

    void add_string_array(const std::string & key,
                          const std::vector<std::string> & values) {
        add_key(key, 9u);
        put_u32(8u); // element type string
        put_u64(static_cast<uint64_t>(values.size()));
        for (const std::string & s : values) put_str(s);
    }

    std::vector<uint8_t> finish() {
        for (int i = 0; i < 8; ++i) {
            bytes[16u + static_cast<size_t>(i)] =
                    static_cast<uint8_t>((kv_count >> (8 * i)) & 0xffu);
        }
        return bytes;
    }
};

std::vector<uint8_t> make_acme_descriptor(bool reversed_order = false) {
    // Validate all facts through structured metadata equivalence.
    struct Entry {
        std::string key;
        int kind; // 0 string, 1 u32, 2 f32, 3 bool
        std::string s;
        uint32_t u = 0u;
        float f = 0.0f;
        bool b = false;
    };
    std::vector<Entry> entries;
    entries.push_back({"general.architecture", 0, "acme-newwave", 0, 0, false});
    entries.push_back({"general.name", 0, "sk-SECRET-MODEL-NAME", 0, 0, false});
    entries.push_back({"general.file_type", 1, "", 15u, 0, false});
    entries.push_back({"general.tokenizer_type", 0, "spm", 0, 0, false});
    entries.push_back({"general.chat_template_family", 0, "chatml", 0, 0, false});
    entries.push_back({"general.tools", 3, "", 0, 0, true});
    entries.push_back(
            {"acme-newwave.block_count", 1, "", 8u, 0, false});
    entries.push_back(
            {"acme-newwave.embedding_length", 1, "", 64u, 0, false});
    entries.push_back(
            {"acme-newwave.context_length", 1, "", 256u, 0, false});
    entries.push_back(
            {"acme-newwave.attention.head_count", 1, "", 4u, 0, false});
    entries.push_back(
            {"acme-newwave.attention.head_count_kv", 1, "", 2u, 0, false});
    entries.push_back(
            {"acme-newwave.attention.key_length", 1, "", 16u, 0, false});
    entries.push_back(
            {"acme-newwave.attention.sliding_window", 1, "", 128u, 0, false});
    entries.push_back(
            {"acme-newwave.rope.dimension_count", 1, "", 16u, 0, false});
    entries.push_back(
            {"acme-newwave.rope.freq_base", 2, "", 0u, 10000.0f, false});
    entries.push_back(
            {"acme-newwave.rope.scaling.type", 0, "none", 0, 0, false});
    entries.push_back({"acme-newwave.vocab_size", 1, "", 32000u, 0, false});
    entries.push_back({"general.unknown_payload", 0, "SECRET_UNKNOWN_VALUE", 0,
                       0, false});

    if (reversed_order) {
        std::vector<Entry> rev(entries.rbegin(), entries.rend());
        entries = rev;
    }

    GgufBuilder b;
    for (const Entry & e : entries) {
        if (e.kind == 0) {
            b.add_string(e.key, e.s);
        } else if (e.kind == 1) {
            b.add_u32(e.key, e.u);
        } else if (e.kind == 2) {
            b.add_f32(e.key, e.f);
        } else {
            b.add_bool(e.key, e.b);
        }
    }
    // Raw payload keys must be validated + discarded, never emitted.
    b.add_string("tokenizer.chat_template",
                 "SECRET_JINJA_TEMPLATE {{ messages }} SECRET");
    b.add_string_array("tokenizer.ggml.tokens",
                       {"SECRET_TOKEN_0", "SECRET_TOKEN_1", "SECRET_TOKEN_2"});
    return b.finish();
}

ModelMetadata equivalent_acme_metadata() {
    ModelMetadata m = base_metadata("acme-newwave");
    m.model_name = "sk-SECRET-STRUCTURED-NAME";
    m.supports_tools = true;
    m.sliding_window = 128u;
    m.rope_dim = 16u;
    m.rope_freq_base = 10000.0;
    m.rope_scaling = "none";
    return m;
}

// ---------------------------------------------------------------------------
// 1. Labels / SHA / limits
// ---------------------------------------------------------------------------

void test_labels_sha_limits() {
    std::printf("[SECTION] labels_sha_limits\n");

    CHECK(sha256_hex(std::string("abc")) ==
          "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
    CHECK(sha256_hex(std::string("")) ==
          "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
    CHECK(sha256_hex(std::string(
                  "abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq")) ==
          "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1");

    CHECK(std::strcmp(code_reason(Code::Ok), "OK") == 0);
    CHECK(std::strcmp(code_reason(Code::BadMagic), "RED:bad-magic") == 0);
    CHECK(std::strcmp(code_reason(Code::UnsupportedLoop),
                      "NODATA:unsupported-loop") == 0);
    CHECK(code_is_red(Code::MalformedMetadata));
    CHECK(!code_is_red(Code::Ok));
    CHECK(code_is_nodata(Code::InsufficientMetadata));
    CHECK(!code_is_nodata(Code::InvalidGeometry));
    CHECK(std::strcmp(kv_sharing_name(KvSharing::Shared), "shared") == 0);
    CHECK(kv_sharing_from_name("Shared") == KvSharing::Shared);
    CHECK(kv_sharing_from_name("unshared") == KvSharing::Separate);
    CHECK(kv_sharing_from_name("bogus") == KvSharing::Unknown);

    OnboardingLimits bad;
    bad.max_descriptor_bytes = 0u;
    std::string reason;
    CHECK(!validate_limits(bad, &reason));
    CHECK(contains(reason, "RED:"));
    CHECK(validate_limits(OnboardingLimits{}, &reason));

    ArchPlugin bad_plugin;
    bad_plugin.arch_name = "bad arch!";
    CHECK(!validate_plugin(bad_plugin, &reason));
    CHECK(contains(reason, "RED:invalid-plugin"));
}

// ---------------------------------------------------------------------------
// 2. Known-architecture control
// ---------------------------------------------------------------------------

void test_known_arch_control() {
    std::printf("[SECTION] known_arch_control\n");

    ModelMetadata m = base_metadata("llama");
    m.template_family = "llama3";
    CapabilityRequest req;
    req.requested_loops = 3u;
    req.requested_hops = 3u;
    req.require_kv_shared = true;
    const ResourceBudget budget = sufficient_budget();
    const OnboardReceipt r =
            onboard_metadata(m, req, budget, OnboardingRegistry::builtin());
    CHECK_MSG(r.ok(), r.reason);
    CHECK(r.code == Code::Ok);
    CHECK(r.reason == "OK");
    CHECK(r.stage == "complete");
    CHECK(r.metadata_validated);
    CHECK(r.known_arch);
    CHECK(!r.generic_fallback);
    CHECK(!r.custom_plugin);
    CHECK(r.resolved_arch == "llama");
    CHECK(r.loop_supported);
    CHECK(r.max_loops == 4u);
    CHECK(r.hop_supported);
    CHECK(r.max_hops == 4u);
    CHECK(r.effective_loops == 3u);
    CHECK(r.effective_hops == 3u);
    CHECK(r.kv_sharing == "shared");
    CHECK(r.loopable_layers == 4u);
    CHECK(r.loop_begin == 2u);
    CHECK(r.loop_end == 6u);
    CHECK(r.effective_context == 256u);
    CHECK(r.tokenizer_compatible);
    CHECK(r.tokenizer_type == "spm");
    CHECK(r.template_compatible);
    CHECK(!r.template_fallback);
    CHECK(r.template_family == "llama3");
    CHECK(r.tools_supported);
    CHECK(r.resource_checked);
    CHECK(r.resource_feasible);
    CHECK(r.hop_feasible);
    CHECK(r.hop_kv_ratio_permille == 1000u);
    CHECK(r.kv_per_token_bytes == 512u);
    CHECK(r.kv_required_bytes == 512u * 256u);
    CHECK(r.total_required_bytes == 4096u + 512u * 256u);
    CHECK(has_value(r.known_capabilities, "loop:max=4"));
    CHECK(has_value(r.known_capabilities, "hop:max=4"));
    CHECK(has_value(r.known_capabilities, "kv-sharing:shared"));
    CHECK(has_value(r.known_capabilities, "tokenizer:spm"));
    CHECK(has_value(r.known_capabilities, "template:llama3"));
    CHECK(has_value(r.known_capabilities, "hop-plan"));
    CHECK(has_value(r.known_capabilities, "resource-plan"));
    CHECK(!has_value(r.missing_capabilities, "loop"));
    CHECK(!has_value(r.missing_capabilities, "hop"));
    CHECK(!has_value(r.limitations, "NODATA:generic-fallback"));
    CHECK(verify_receipt(r));
    CHECK(r.canonical_json.find("cyber_llama.model_onboarding.v1") !=
          std::string::npos);
    CHECK(!contains(r.canonical_json, "synthetic-model"));
}

// ---------------------------------------------------------------------------
// 3. Unseen architecture fallback control
// ---------------------------------------------------------------------------

void test_unseen_fallback_control() {
    std::printf("[SECTION] unseen_fallback_control\n");

    ModelMetadata m = base_metadata("acme-newwave");
    const ResourceBudget budget = sufficient_budget();
    OnboardReceipt r =
            onboard_metadata(m, CapabilityRequest{}, budget,
                             OnboardingRegistry::builtin());
    CHECK_MSG(r.ok(), r.reason);
    CHECK(!r.known_arch);
    CHECK(r.generic_fallback);
    CHECK(!r.custom_plugin);
    CHECK(r.resolved_arch == "generic-fallback");
    CHECK(!r.loop_supported);
    CHECK(r.max_loops == 1u);
    CHECK(!r.hop_supported);
    CHECK(r.max_hops == 1u);
    CHECK(r.kv_sharing == "unknown");
    CHECK(r.loopable_layers == 0u);
    CHECK(r.tokenizer_compatible);
    CHECK(r.template_compatible);
    CHECK(!r.template_fallback);
    CHECK(r.resource_feasible);
    CHECK(has_value(r.missing_capabilities, "loop"));
    CHECK(has_value(r.missing_capabilities, "hop"));
    CHECK(has_value(r.missing_capabilities, "kv-sharing:shared"));
    CHECK(has_value(r.limitations, "NODATA:generic-fallback"));
    CHECK(has_value(r.limitations, "NODATA:loop-not-negotiated"));
    CHECK(has_value(r.limitations, "NODATA:hop-not-negotiated"));
    CHECK(!has_value(r.known_capabilities, "loop:max=1"));
    CHECK(verify_receipt(r));

    CapabilityRequest loop_req;
    loop_req.requested_loops = 2u;
    OnboardReceipt lr =
            onboard_metadata(m, loop_req, budget,
                             OnboardingRegistry::builtin());
    CHECK(!lr.ok());
    CHECK(lr.code == Code::UnsupportedLoop);
    CHECK(lr.reason == "NODATA:unsupported-loop");
    CHECK(lr.stage == "negotiate");
    CHECK(lr.canonical_json.empty() == false);
    CHECK(verify_receipt(lr));

    CapabilityRequest hop_req;
    hop_req.requested_hops = 2u;
    OnboardReceipt hr =
            onboard_metadata(m, hop_req, budget,
                             OnboardingRegistry::builtin());
    CHECK(hr.code == Code::UnsupportedHop);
    CHECK(hr.reason == "NODATA:unsupported-hop");

    CapabilityRequest shared_req;
    shared_req.require_kv_shared = true;
    OnboardReceipt sr =
            onboard_metadata(m, shared_req, budget,
                             OnboardingRegistry::builtin());
    CHECK(sr.code == Code::KvPolicyUnsupported);
    CHECK(sr.reason == "NODATA:kv-sharing-unavailable");

    // Missing template hint is not critical: generic template fallback flagged.
    ModelMetadata no_template = m;
    no_template.template_family.clear();
    OnboardReceipt tr =
            onboard_metadata(no_template, CapabilityRequest{}, budget,
                             OnboardingRegistry::builtin());
    CHECK(tr.ok());
    CHECK(tr.template_fallback);
    CHECK(tr.template_family == "generic");
    CHECK(has_value(tr.missing_capabilities, "template:explicit"));
    CHECK(has_value(tr.limitations, "NODATA:template-generic-fallback"));

    // Fallback disabled is fail-closed.
    OnboardOptions opts;
    opts.allow_generic_fallback = false;
    OnboardReceipt dr =
            onboard_metadata(m, CapabilityRequest{}, budget,
                             OnboardingRegistry::builtin(), opts);
    CHECK(dr.code == Code::GenericFallbackDisabled);
    CHECK(dr.reason == "NODATA:generic-fallback-disabled");
    CHECK(dr.stage == "descriptor");
}

// ---------------------------------------------------------------------------
// 4. Plugin registration enables capability / loop / hop / custom quant
// ---------------------------------------------------------------------------

void test_plugin_registration() {
    std::printf("[SECTION] plugin_registration\n");

    OnboardingRegistry reg(true);
    CHECK(reg.has_plugin("llama"));
    CHECK(reg.has_plugin("llama3"));
    CHECK(reg.is_builtin("llama"));
    const std::vector<std::string> before = reg.list_architectures();
    CHECK(!before.empty());

    ModelMetadata m = base_metadata("acme-newwave");
    const ResourceBudget budget = sufficient_budget();
    CapabilityRequest req;
    req.requested_loops = 2u;
    req.requested_hops = 2u;
    OnboardReceipt pre = onboard_metadata(m, req, budget, reg);
    CHECK(pre.code == Code::UnsupportedLoop);

    ArchPlugin plugin = make_acme_plugin();
    std::string why;
    CHECK_MSG(reg.register_plugin(plugin, &why), why);
    CHECK(reg.has_plugin("acme-newwave"));
    CHECK(reg.has_plugin("acme-newwave-v1"));
    CHECK(!reg.is_builtin("acme-newwave"));

    OnboardReceipt post = onboard_metadata(m, req, budget, reg);
    CHECK_MSG(post.ok(), post.reason);
    CHECK(post.known_arch);
    CHECK(!post.generic_fallback);
    CHECK(post.custom_plugin);
    CHECK(post.resolved_arch == "acme-newwave");
    CHECK(post.loop_supported);
    CHECK(post.hop_supported);
    CHECK(post.max_loops == 4u);
    CHECK(post.max_hops == 4u);
    CHECK(post.effective_loops == 2u);
    CHECK(post.effective_hops == 2u);
    CHECK(post.kv_sharing == "shared");
    CHECK(post.loopable_layers == 4u);
    CHECK(post.loop_begin == 2u);
    CHECK(post.loop_end == 6u);
    CHECK(post.hop_feasible);
    CHECK(has_value(post.known_capabilities, "loop:max=4"));
    CHECK(has_value(post.known_capabilities, "hop:max=4"));
    CHECK(has_value(post.known_capabilities, "hop-plan"));
    CHECK(!has_value(post.missing_capabilities, "loop"));
    CHECK(!has_value(post.limitations, "NODATA:generic-fallback"));
    CHECK(verify_receipt(post));

    // Alias resolves to the same registered plugin.
    ModelMetadata alias = m;
    alias.architecture = "acme-newwave-v1";
    OnboardReceipt ar = onboard_metadata(alias, req, budget, reg);
    CHECK_MSG(ar.ok(), ar.reason);
    CHECK(ar.known_arch);
    CHECK(ar.resolved_arch == "acme-newwave");
    CHECK(ar.custom_plugin);

    // Custom quantization requires plugin declaration.
    ModelMetadata cq = base_metadata("acme-quant");
    cq.quantization = "ACME_Q4";
    cq.file_type.reset();
    OnboardReceipt cq_pre = onboard_metadata(cq, CapabilityRequest{}, budget, reg);
    CHECK(cq_pre.code == Code::UnsupportedQuantization);
    CHECK(cq_pre.reason == "NODATA:unsupported-quantization");
    ArchPlugin qplugin;
    qplugin.arch_name = "acme-quant";
    qplugin.kv_sharing = KvSharing::Shared;
    qplugin.supported_quantizations = {"acme_q4"};
    CHECK(reg.register_plugin(qplugin, &why));
    OnboardReceipt cq_post =
            onboard_metadata(cq, CapabilityRequest{}, budget, reg);
    CHECK_MSG(cq_post.ok(), cq_post.reason);
    CHECK(cq_post.quantization == "ACME_Q4");
    CHECK(cq_post.custom_plugin);
    CHECK(has_value(cq_post.known_capabilities, "quantization:ACME_Q4"));

    // Plugin can supply tool negotiation.
    ModelMetadata nt = base_metadata("acme-tools");
    nt.supports_tools = false;
    CapabilityRequest treq;
    treq.require_tools = true;
    ArchPlugin tplugin;
    tplugin.arch_name = "acme-tools";
    tplugin.kv_sharing = KvSharing::Shared;
    tplugin.supports_tools = true;
    CHECK(reg.register_plugin(tplugin, &why));
    OnboardReceipt tr = onboard_metadata(nt, treq, budget, reg);
    CHECK_MSG(tr.ok(), tr.reason);
    CHECK(tr.tools_supported);
    CHECK(has_value(tr.known_capabilities, "tools"));
}

// ---------------------------------------------------------------------------
// 5. Plugin validation / duplicate rejection
// ---------------------------------------------------------------------------

void test_plugin_validation() {
    std::printf("[SECTION] plugin_validation\n");

    OnboardingRegistry reg(true);
    std::string why;
    ArchPlugin dup;
    dup.arch_name = "llama";
    dup.kv_sharing = KvSharing::Shared;
    CHECK(!reg.register_plugin(dup, &why));
    CHECK(why == "RED:duplicate-plugin");

    ArchPlugin dup_alias;
    dup_alias.arch_name = "other";
    dup_alias.aliases = {"llama3"};
    dup_alias.kv_sharing = KvSharing::Shared;
    CHECK(!reg.register_plugin(dup_alias, &why));
    CHECK(why == "RED:duplicate-plugin");

    ArchPlugin invalid = make_acme_plugin();
    invalid.arch_name = "bad arch!";
    CHECK(!reg.register_plugin(invalid, &why));
    CHECK(why == "RED:invalid-plugin");

    invalid = make_acme_plugin();
    invalid.loop_supported = false;
    invalid.max_loops = 2u;
    CHECK(!reg.register_plugin(invalid, &why));
    CHECK(why == "RED:invalid-plugin");

    invalid = make_acme_plugin();
    invalid.loop_supported = false;
    invalid.hop_supported = true;
    invalid.max_hops = 2u;
    CHECK(!reg.register_plugin(invalid, &why));
    CHECK(why == "RED:invalid-plugin");

    invalid = make_acme_plugin();
    invalid.supported_templates = {"bogus-template"};
    CHECK(!reg.register_plugin(invalid, &why));
    CHECK(why == "RED:invalid-plugin");

    invalid = make_acme_plugin();
    invalid.loop_begin_bp = 7000u;
    invalid.loop_end_bp = 3000u;
    CHECK(!reg.register_plugin(invalid, &why));
    CHECK(why == "RED:invalid-plugin");

    ArchPlugin ok = make_acme_plugin();
    CHECK(reg.register_plugin(ok, &why));
    CHECK(!reg.register_plugin(ok, &why));
    CHECK(why == "RED:duplicate-plugin");
    CHECK(reg.find_plugin("ACME-NEWWAVE") != nullptr);
}

// ---------------------------------------------------------------------------
// 6. Missing critical fields -> typed NODATA fail-closed
// ---------------------------------------------------------------------------

void test_missing_critical_fields() {
    std::printf("[SECTION] missing_critical_fields\n");

    const ResourceBudget budget = sufficient_budget();
    struct Case {
        const char * label;
        void (*mutate)(ModelMetadata &);
        const char * expected;
    };
    const Case cases[] = {
        {"architecture", [](ModelMetadata & m) { m.architecture.clear(); },
         "NODATA:missing-architecture"},
        {"n_layers", [](ModelMetadata & m) { m.n_layers.reset(); },
         "NODATA:missing-n-layers"},
        {"n_embd", [](ModelMetadata & m) { m.n_embd.reset(); },
         "NODATA:missing-n-embd"},
        {"n_heads", [](ModelMetadata & m) { m.n_heads.reset(); },
         "NODATA:missing-n-heads"},
        {"n_kv_heads", [](ModelMetadata & m) { m.n_kv_heads.reset(); },
         "NODATA:missing-n-kv-heads"},
        {"context_length", [](ModelMetadata & m) { m.context_length.reset(); },
         "NODATA:missing-context-length"},
        {"vocab_size", [](ModelMetadata & m) { m.vocab_size.reset(); },
         "NODATA:missing-vocab-size"},
        {"quantization",
         [](ModelMetadata & m) {
             m.quantization.clear();
             m.file_type.reset();
         },
         "NODATA:missing-quantization"},
        {"tokenizer_type", [](ModelMetadata & m) { m.tokenizer_type.clear(); },
         "NODATA:missing-tokenizer-type"},
        {"expert_count",
         [](ModelMetadata & m) {
             m.is_moe = true;
             m.n_experts.reset();
         },
         "NODATA:missing-expert-count"},
    };
    for (const Case & c : cases) {
        ModelMetadata m = base_metadata("acme-missing");
        c.mutate(m);
        OnboardReceipt r =
                onboard_metadata(m, CapabilityRequest{}, budget,
                                 OnboardingRegistry::builtin());
        CHECK_MSG(!r.ok(), c.label);
        CHECK_MSG(r.reason == c.expected, r.reason + " != " + c.expected);
        CHECK_MSG(code_is_nodata(r.code), c.label);
        CHECK_MSG(r.stage == "validate", c.label);
        CHECK_MSG(verify_receipt(r), c.label);
    }
}

// ---------------------------------------------------------------------------
// 7. Malformed / overflow / bounds / geometry rejections
// ---------------------------------------------------------------------------

void test_malformed_and_bounds() {
    std::printf("[SECTION] malformed_and_bounds\n");

    const ResourceBudget budget = sufficient_budget();
    auto check_parse = [&](const std::vector<uint8_t> & bytes,
                           Code expected_code, const std::string & expected_reason,
                           const char * label) {
        OnboardReceipt r =
                onboard_bytes(bytes, CapabilityRequest{}, budget,
                              OnboardingRegistry::builtin());
        CHECK_MSG(!r.ok(), label);
        CHECK_MSG(r.stage == "probe", label);
        CHECK_MSG(r.code == expected_code, label);
        CHECK_MSG(r.reason == expected_reason,
                  std::string(label) + " got " + r.reason);
        CHECK_MSG(verify_receipt(r), label);
    };

    {
        std::vector<uint8_t> b = {'N', 'O', 'P', 'E', 0, 0, 0, 0};
        check_parse(b, Code::BadMagic, "RED:bad-magic", "bad magic");
    }
    {
        GgufBuilder g;
        g.bytes.clear();
        g.bytes.insert(g.bytes.end(), {'G', 'G', 'U', 'F'});
        // version 4
        g.bytes.push_back(4);
        g.bytes.push_back(0);
        g.bytes.push_back(0);
        g.bytes.push_back(0);
        for (int i = 0; i < 16; ++i) g.bytes.push_back(0);
        check_parse(g.bytes, Code::UnsupportedVersion,
                    "RED:unsupported-version", "bad version");
    }
    {
        GgufBuilder g;
        g.add_string("general.architecture", "acme");
        std::vector<uint8_t> b = g.finish();
        b.resize(b.size() - 3u);
        check_parse(b, Code::Truncated, "RED:truncated", "truncated");
    }
    {
        GgufBuilder g;
        g.add_u32("general.file_type", 15u);
        std::vector<uint8_t> b = g.finish();
        b.push_back(0xAAu);
        check_parse(b, Code::MalformedMetadata, "RED:trailing-bytes",
                    "trailing bytes");
    }
    {
        GgufBuilder g;
        g.add_key("general.architecture", 99u);
        check_parse(g.finish(), Code::UnsupportedType, "RED:unsupported-type",
                    "bad type");
    }
    {
        GgufBuilder g;
        g.add_string("general.architecture", "acme");
        g.add_string("general.architecture", "again");
        check_parse(g.finish(), Code::MalformedMetadata, "RED:duplicate-key",
                    "duplicate key");
    }
    {
        GgufBuilder g;
        g.add_u32(std::string("bad key") + static_cast<char>(1), 1u);
        check_parse(g.finish(), Code::MalformedMetadata, "RED:bad-key",
                    "bad key");
    }
    {
        GgufBuilder g;
        g.add_bool("general.tools", true);
        // overwrite bool byte 1 -> 2
        g.bytes.back() = 2u;
        check_parse(g.finish(), Code::MalformedMetadata, "RED:bad-bool",
                    "bad bool");
    }
    {
        GgufBuilder g;
        g.add_string("general.architecture", "acme");
        g.tensor_count = 1u;
        std::vector<uint8_t> b = g.finish();
        for (int i = 0; i < 8; ++i) {
            b[8u + static_cast<size_t>(i)] =
                    static_cast<uint8_t>((1ULL >> (8 * i)) & 0xffu);
        }
        check_parse(b, Code::MalformedMetadata, "RED:unsupported-tensor-table",
                    "tensor table");
    }
    {
        // u64 overflow into a u32 field.
        GgufBuilder g;
        g.add_string("general.architecture", "acme");
        g.add_u64("acme.block_count", 0x100000000ULL);
        check_parse(g.finish(), Code::Overflow, "RED:overflow", "u32 overflow");
    }
    {
        // Large-but-bounded kv count exceeds the explicit limit.
        GgufBuilder g;
        g.add_string("general.architecture", "acme");
        std::vector<uint8_t> b = g.finish();
        // Patch kv_count at offset 16 to 100000.
        const uint64_t big = 100000ULL;
        for (int i = 0; i < 8; ++i) {
            b[16u + static_cast<size_t>(i)] =
                    static_cast<uint8_t>((big >> (8 * i)) & 0xffu);
        }
        check_parse(b, Code::LimitExceeded, "RED:limit-exceeded",
                    "kv count limit");
    }
    {
        GgufBuilder g;
        g.add_string("general.architecture", "acme");
        std::vector<uint8_t> b = g.finish();
        OnboardOptions opts;
        opts.limits.max_descriptor_bytes = 16u;
        OnboardReceipt r =
                onboard_bytes(b, CapabilityRequest{}, budget,
                              OnboardingRegistry::builtin(), opts, opts.limits);
        CHECK(r.code == Code::LimitExceeded);
        CHECK(r.stage == "probe");
    }
    {
        // Array count exceeds remaining bytes -> truncated.
        GgufBuilder g;
        g.add_key("tokenizer.ggml.tokens", 9u);
        g.put_u32(8u);
        g.put_u64(1000u);
        g.put_str("only-one");
        OnboardReceipt r =
                onboard_bytes(g.finish(), CapabilityRequest{}, budget,
                              OnboardingRegistry::builtin());
        CHECK(r.code == Code::Truncated);
        CHECK(r.stage == "probe");
    }
    {
        // Array count exceeds limit.
        GgufBuilder g;
        g.add_key("tokenizer.ggml.tokens", 9u);
        g.put_u32(8u);
        g.put_u64(200000u);
        OnboardReceipt r =
                onboard_bytes(g.finish(), CapabilityRequest{}, budget,
                              OnboardingRegistry::builtin());
        CHECK(r.code == Code::LimitExceeded);
    }

    // Structured geometry / metadata validation failures.
    auto check_meta_failure = [&](const ModelMetadata & m, Code expected_code,
                                  const std::string & expected_reason,
                                  const char * label) {
        OnboardReceipt r =
                onboard_metadata(m, CapabilityRequest{}, budget,
                                 OnboardingRegistry::builtin());
        CHECK_MSG(!r.ok(), label);
        CHECK_MSG(r.code == expected_code,
                  std::string(label) + " code mismatch");
        CHECK_MSG(r.reason == expected_reason,
                  std::string(label) + " got " + r.reason);
    };
    {
        ModelMetadata m = base_metadata("acme");
        m.n_kv_heads = 8u; // > n_heads
        check_meta_failure(m, Code::InvalidGeometry, "RED:invalid-geometry",
                           "kv heads > heads");
    }
    {
        ModelMetadata m = base_metadata("acme");
        m.n_embd = 65u; // not divisible by n_heads
        check_meta_failure(m, Code::InvalidGeometry, "RED:invalid-geometry",
                           "embd divisibility");
    }
    {
        ModelMetadata m = base_metadata("acme");
        m.head_dim = 8u; // != 64/4
        check_meta_failure(m, Code::InvalidGeometry, "RED:invalid-geometry",
                           "head dim mismatch");
    }
    {
        ModelMetadata m = base_metadata("acme");
        m.n_layers = 0u;
        check_meta_failure(m, Code::InvalidGeometry, "RED:invalid-geometry",
                           "zero layers");
    }
    {
        ModelMetadata m = base_metadata("acme");
        m.n_layers = kMaxLayers + 1u;
        check_meta_failure(m, Code::LimitExceeded, "RED:limit-exceeded",
                           "layer limit");
    }
    {
        ModelMetadata m = base_metadata("acme");
        m.quantization = "Q8_0"; // conflicts with file_type 15 -> Q4_K_M
        check_meta_failure(m, Code::QuantizationMismatch,
                           "RED:quantization-mismatch", "quant mismatch");
    }
    {
        ModelMetadata m = base_metadata("acme");
        m.quantization.clear();
        m.file_type = 999;
        check_meta_failure(m, Code::UnsupportedQuantization,
                           "NODATA:unsupported-quantization",
                           "unknown file type");
    }
    {
        ModelMetadata m = base_metadata("acme");
        m.rope_scaling = "fancy";
        check_meta_failure(m, Code::UnsupportedRopeScaling,
                           "NODATA:unsupported-rope-scaling",
                           "rope scaling");
    }
    {
        ModelMetadata m = base_metadata("acme");
        m.rope_dim = 32u; // > head_dim
        check_meta_failure(m, Code::InvalidGeometry, "RED:invalid-geometry",
                           "rope dim");
    }
    {
        ModelMetadata m = base_metadata("acme");
        m.loop_windows = {{2u, 4u}, {5u, 6u}}; // gap
        check_meta_failure(m, Code::InvalidLoopWindow, "RED:invalid-loop-window",
                           "loop window gap");
    }
}

// ---------------------------------------------------------------------------
// 8. Descriptor bytes equivalence, ordering, no secret/raw payload
// ---------------------------------------------------------------------------

void test_descriptor_bytes_and_secrets() {
    std::printf("[SECTION] descriptor_bytes_and_secrets\n");

    const std::vector<uint8_t> bytes = make_acme_descriptor(false);
    const std::vector<uint8_t> reversed = make_acme_descriptor(true);
    const ResourceBudget budget = sufficient_budget();
    CapabilityRequest req;
    req.required_context = 128u;

    OnboardReceipt from_bytes =
            onboard_bytes(bytes, req, budget, OnboardingRegistry::builtin());
    CHECK_MSG(from_bytes.ok(), from_bytes.reason);
    CHECK(from_bytes.known_arch == false);
    CHECK(from_bytes.generic_fallback);
    CHECK(from_bytes.effective_context == 128u);
    CHECK(from_bytes.kv_required_bytes == 512u * 128u);
    CHECK(verify_receipt(from_bytes));
    CHECK(!contains(from_bytes.canonical_json, "SECRET"));
    CHECK(!contains(from_bytes.canonical_json, "sk-"));
    CHECK(!contains(from_bytes.canonical_json, "JINJA"));
    CHECK(!contains(from_bytes.canonical_json, "tokenizer.chat_template"));
    CHECK(!contains(from_bytes.canonical_json, "model_name"));
    CHECK(!contains(from_bytes.canonical_json, "synthetic-model"));

    OnboardReceipt from_meta =
            onboard_metadata(equivalent_acme_metadata(), req, budget,
                             OnboardingRegistry::builtin());
    CHECK_MSG(from_meta.ok(), from_meta.reason);
    CHECK(!contains(from_meta.canonical_json, "SECRET"));
    CHECK(from_meta.canonical_json == from_bytes.canonical_json);
    CHECK(from_meta.sha256 == from_bytes.sha256);

    OnboardReceipt from_reversed =
            onboard_bytes(reversed, req, budget,
                          OnboardingRegistry::builtin());
    CHECK(from_reversed.ok());
    CHECK(from_reversed.canonical_json == from_bytes.canonical_json);
    CHECK(from_reversed.sha256 == from_bytes.sha256);

    ParseResult parsed = parse_descriptor_bytes(bytes);
    CHECK(parsed.code == Code::Ok);
    CHECK(parsed.kv_entries > 0u);
    CHECK(parsed.metadata.architecture == "acme-newwave");
    CHECK(parsed.metadata.sliding_window.has_value());
    CHECK(*parsed.metadata.sliding_window == 128u);
    CHECK(parsed.metadata.supports_tools);
    CHECK(parsed.metadata.model_name.empty()); // never retained
    CHECK(parsed.metadata.quantization.empty()); // resolved from file_type later
}

// ---------------------------------------------------------------------------
// 9. Compatibility failures (template / tokenizer / tools)
// ---------------------------------------------------------------------------

void test_compatibility_failures() {
    std::printf("[SECTION] compatibility_failures\n");

    const ResourceBudget budget = sufficient_budget();
    auto check_meta = [&](const ModelMetadata & m, const CapabilityRequest & req,
                          Code expected_code, const std::string & expected_reason,
                          const char * label) {
        OnboardReceipt r =
                onboard_metadata(m, req, budget, OnboardingRegistry::builtin());
        CHECK_MSG(!r.ok(), label);
        CHECK_MSG(r.code == expected_code,
                  std::string(label) + " code mismatch");
        CHECK_MSG(r.reason == expected_reason,
                  std::string(label) + " got " + r.reason);
    };

    {
        ModelMetadata m = base_metadata("acme-newwave");
        m.tokenizer_type = "tiktoken";
        check_meta(m, CapabilityRequest{}, Code::UnsupportedTokenizer,
                   "NODATA:unsupported-tokenizer", "unsupported tokenizer");
    }
    {
        ModelMetadata m = base_metadata("llama");
        m.tokenizer_type = "byte"; // not declared by llama plugin
        check_meta(m, CapabilityRequest{}, Code::UnsupportedTokenizer,
                   "NODATA:unsupported-tokenizer", "llama tokenizer mismatch");
    }
    {
        ModelMetadata m = base_metadata("acme-newwave");
        m.template_family = "fancy";
        check_meta(m, CapabilityRequest{}, Code::UnsupportedTemplate,
                   "NODATA:unsupported-template", "unknown template");
    }
    {
        ModelMetadata m = base_metadata("llama");
        m.template_family = "gemma"; // known family but not declared by llama
        check_meta(m, CapabilityRequest{}, Code::UnsupportedTemplate,
                   "NODATA:unsupported-template", "llama template mismatch");
    }
    {
        ModelMetadata m = base_metadata("llama");
        m.tokenizer_type = "llama"; // alias normalizes to spm
        m.template_family = "ChatML"; // normalizes to chatml
        OnboardReceipt r =
                onboard_metadata(m, CapabilityRequest{}, budget,
                                 OnboardingRegistry::builtin());
        CHECK_MSG(r.ok(), r.reason);
        CHECK(r.tokenizer_type == "spm");
        CHECK(r.template_family == "chatml");
    }
    {
        ModelMetadata m = base_metadata("acme-newwave");
        m.supports_tools = false;
        CapabilityRequest req;
        req.require_tools = true;
        check_meta(m, req, Code::UnsupportedCapability,
                   "NODATA:tools-unavailable", "tools unavailable");
        req = CapabilityRequest{};
        req.require_reasoning = true;
        check_meta(m, req, Code::UnsupportedCapability,
                   "NODATA:reasoning-unavailable", "reasoning unavailable");
    }
}

// ---------------------------------------------------------------------------
// 10. Resource / hop feasibility
// ---------------------------------------------------------------------------

void test_resource_and_hop_feasibility() {
    std::printf("[SECTION] resource_and_hop_feasibility\n");

    ModelMetadata m = base_metadata("llama");

    {
        ResourceBudget b = sufficient_budget();
        b.known = false;
        OnboardReceipt r =
                onboard_metadata(m, CapabilityRequest{}, b,
                                 OnboardingRegistry::builtin());
        CHECK(r.code == Code::ResourceBudgetUnknown);
        CHECK(r.reason == "NODATA:resource-budget-unknown");
        CHECK(r.stage == "resource");
    }
    {
        ResourceBudget b = sufficient_budget();
        b.weights_known = false;
        OnboardReceipt r =
                onboard_metadata(m, CapabilityRequest{}, b,
                                 OnboardingRegistry::builtin());
        CHECK(r.code == Code::WeightsUnknown);
        CHECK(r.reason == "NODATA:weights-size-unknown");
    }
    {
        ResourceBudget b = sufficient_budget();
        b.kv_element_bits = 3u;
        OnboardReceipt r =
                onboard_metadata(m, CapabilityRequest{}, b,
                                 OnboardingRegistry::builtin());
        CHECK(r.code == Code::InvalidBudget);
        CHECK(r.reason == "RED:invalid-resource-budget");
    }
    {
        // Exact KV math: 8 layers * 2 kv * 16 dim * 16 bits / 8 = 512 B/tok.
        ResourceBudget b = sufficient_budget();
        b.weights_bytes = 4096u;
        b.vram_free_bytes = 4096u + 512u * 256u;
        OnboardReceipt r =
                onboard_metadata(m, CapabilityRequest{}, b,
                                 OnboardingRegistry::builtin());
        CHECK_MSG(r.ok(), r.reason);
        CHECK(r.kv_per_token_bytes == 512u);
        CHECK(r.kv_required_bytes == 131072u);
        CHECK(r.total_required_bytes == 135168u);
        CHECK(r.total_required_bytes == b.vram_free_bytes);

        b.vram_free_bytes -= 1u;
        OnboardReceipt r2 =
                onboard_metadata(m, CapabilityRequest{}, b,
                                 OnboardingRegistry::builtin());
        CHECK(r2.code == Code::InsufficientMemory);
        CHECK(r2.reason == "RED:insufficient-memory");
        CHECK(r2.stage == "resource");
    }
    {
        // Addition overflow in total requirement -> RED:overflow.
        ResourceBudget b = sufficient_budget();
        b.weights_bytes = std::numeric_limits<uint64_t>::max() - 4u;
        b.reserved_other_bytes = 0u;
        OnboardReceipt r =
                onboard_metadata(m, CapabilityRequest{}, b,
                                 OnboardingRegistry::builtin());
        CHECK(r.code == Code::Overflow);
        CHECK(r.reason == "RED:overflow");
    }
    {
        // Resource plan disabled is OK with explicit typed limitation.
        OnboardOptions opts;
        opts.require_resource_plan = false;
        OnboardReceipt r =
                onboard_metadata(m, CapabilityRequest{}, ResourceBudget{}, 
                                 OnboardingRegistry::builtin(), opts);
        CHECK_MSG(r.ok(), r.reason);
        CHECK(!r.resource_checked);
        CHECK(!r.resource_feasible);
        CHECK(!r.hop_feasible);
        CHECK(has_value(r.missing_capabilities, "resource-plan"));
        CHECK(has_value(r.limitations, "NODATA:resource-plan-unchecked"));
    }
    {
        // Context negotiation.
        CapabilityRequest req;
        req.required_context = 257u;
        OnboardReceipt r =
                onboard_metadata(m, req, sufficient_budget(),
                                 OnboardingRegistry::builtin());
        CHECK(r.code == Code::UnsupportedContext);
        CHECK(r.reason == "NODATA:unsupported-context");
        req.required_context = 128u;
        OnboardReceipt r2 =
                onboard_metadata(m, req, sufficient_budget(),
                                 OnboardingRegistry::builtin());
        CHECK_MSG(r2.ok(), r2.reason);
        CHECK(r2.effective_context == 128u);
        CHECK(r2.kv_required_bytes == 512u * 128u);
    }
    {
        CapabilityRequest req;
        req.requested_loops = 5u; // llama max 4
        OnboardReceipt r =
                onboard_metadata(m, req, sufficient_budget(),
                                 OnboardingRegistry::builtin());
        CHECK(r.code == Code::LoopLimitExceeded);
        CHECK(r.reason == "NODATA:loop-limit-exceeded");

        req = CapabilityRequest{};
        req.requested_hops = 5u;
        OnboardReceipt r2 =
                onboard_metadata(m, req, sufficient_budget(),
                                 OnboardingRegistry::builtin());
        CHECK(r2.code == Code::HopLimitExceeded);
        CHECK(r2.reason == "NODATA:hop-limit-exceeded");

        req = CapabilityRequest{};
        req.requested_loops = 9u;
        OnboardReceipt r3 =
                onboard_metadata(m, req, sufficient_budget(),
                                 OnboardingRegistry::builtin());
        CHECK(r3.code == Code::InvalidRequest);
        CHECK(r3.reason == "RED:invalid-request");
    }
    {
        // Quantization requirement mismatch.
        CapabilityRequest req;
        req.required_quantization = "Q8_0";
        OnboardReceipt r =
                onboard_metadata(m, req, sufficient_budget(),
                                 OnboardingRegistry::builtin());
        CHECK(r.code == Code::UnsupportedQuantization);
        req.required_quantization = "q4_k_m";
        OnboardReceipt r2 =
                onboard_metadata(m, req, sufficient_budget(),
                                 OnboardingRegistry::builtin());
        CHECK_MSG(r2.ok(), r2.reason);
    }
}

// ---------------------------------------------------------------------------
// 11. Hop window / state-commit / KV policy constraints
// ---------------------------------------------------------------------------

void test_hop_and_state_constraints() {
    std::printf("[SECTION] hop_and_state_constraints\n");

    const ResourceBudget budget = sufficient_budget();
    OnboardingRegistry reg(true);
    std::string why;

    {
        // Small model: loopable window 2 layers < requested 4 hops.
        ArchPlugin p;
        p.arch_name = "acme-small";
        p.loop_supported = true;
        p.max_loops = 4u;
        p.hop_supported = true;
        p.max_hops = 4u;
        p.kv_sharing = KvSharing::Shared;
        p.final_pass_state_commit = true;
        p.loop_begin_bp = 0u;
        p.loop_end_bp = 10000u;
        CHECK(reg.register_plugin(p, &why));
        ModelMetadata m;
        m.architecture = "acme-small";
        m.n_layers = 2u;
        m.n_embd = 64u;
        m.n_heads = 4u;
        m.n_kv_heads = 2u;
        m.context_length = 256u;
        m.vocab_size = 1000u;
        m.quantization = "Q4_K_M";
        m.tokenizer_type = "spm";
        m.template_family = "chatml";
        CapabilityRequest req;
        req.requested_hops = 4u;
        OnboardReceipt r = onboard_metadata(m, req, budget, reg);
        CHECK(r.code == Code::HopWindowInsufficient);
        CHECK(r.reason == "NODATA:hop-window-insufficient");
        req.requested_hops = 2u;
        OnboardReceipt r2 = onboard_metadata(m, req, budget, reg);
        CHECK_MSG(r2.ok(), r2.reason);
        CHECK(r2.loopable_layers == 2u);
    }
    {
        // Separate KV policy rejects loops > 1.
        ArchPlugin p;
        p.arch_name = "acme-separate";
        p.loop_supported = true;
        p.max_loops = 4u;
        p.kv_sharing = KvSharing::Separate;
        CHECK(reg.register_plugin(p, &why));
        ModelMetadata m = base_metadata("acme-separate");
        CapabilityRequest req;
        req.requested_loops = 2u;
        OnboardReceipt r = onboard_metadata(m, req, budget, reg);
        CHECK(r.code == Code::KvPolicyUnsupported);
        CHECK(r.reason == "NODATA:kv-policy-unsupported");
    }
    {
        // Hybrid/SSM state needs final-pass commit for loops > 1.
        ArchPlugin p;
        p.arch_name = "acme-ssm";
        p.loop_supported = true;
        p.max_loops = 4u;
        p.kv_sharing = KvSharing::Shared;
        p.final_pass_state_commit = false;
        p.loop_begin_bp = 2500u;
        p.loop_end_bp = 7500u;
        CHECK(reg.register_plugin(p, &why));
        ModelMetadata m = base_metadata("acme-ssm");
        m.is_ssm = true;
        m.ssm_state_size = 16u;
        CapabilityRequest req;
        req.requested_loops = 2u;
        OnboardReceipt r = onboard_metadata(m, req, budget, reg);
        CHECK(r.code == Code::StateCommitIncompatible);
        CHECK(r.reason == "NODATA:state-commit-incompatible");
        OnboardReceipt baseline =
                onboard_metadata(m, CapabilityRequest{}, budget, reg);
        CHECK(baseline.ok());
        CHECK(has_value(baseline.known_capabilities, "ssm"));
        p.final_pass_state_commit = true;
        ArchPlugin p2 = p;
        p2.arch_name = "acme-ssm-ok";
        CHECK(reg.register_plugin(p2, &why));
        m.architecture = "acme-ssm-ok";
        OnboardReceipt ok = onboard_metadata(m, req, budget, reg);
        CHECK_MSG(ok.ok(), ok.reason);
        CHECK(ok.effective_loops == 2u);
        CHECK(has_value(ok.known_capabilities, "ssm"));
    }
    {
        // MoE hints accepted in baseline and flagged when used count absent.
        ModelMetadata m = base_metadata("acme-moe");
        m.is_moe = true;
        m.n_experts = 8u;
        m.n_experts_used.reset();
        OnboardReceipt r =
                onboard_metadata(m, CapabilityRequest{}, budget,
                                 OnboardingRegistry::builtin());
        CHECK_MSG(r.ok(), r.reason);
        CHECK(r.is_moe);
        CHECK(r.n_experts == 8u);
        CHECK(has_value(r.known_capabilities, "moe"));
        CHECK(has_value(r.limitations, "NODATA:expert-used-count-unknown"));
    }
}

// ---------------------------------------------------------------------------
// 12. Tamper / determinism / ambiguous input
// ---------------------------------------------------------------------------

void test_tamper_determinism_ambiguous() {
    std::printf("[SECTION] tamper_determinism_ambiguous\n");

    const ModelMetadata m = base_metadata("llama");
    const ResourceBudget budget = sufficient_budget();
    const CapabilityRequest req;
    const OnboardReceipt r1 =
            onboard_metadata(m, req, budget, OnboardingRegistry::builtin());
    const OnboardReceipt r2 =
            onboard_metadata(m, req, budget, OnboardingRegistry::builtin());
    CHECK_MSG(r1.ok(), r1.reason);
    CHECK(r1.canonical_json == r2.canonical_json);
    CHECK(r1.sha256 == r2.sha256);
    CHECK(r1.sha256.size() == 64u);
    CHECK(verify_receipt(r1));

    std::string reason;
    OnboardReceipt t1 = r1;
    t1.canonical_json.push_back(' ');
    CHECK(!verify_receipt(t1, &reason));
    CHECK(reason == "RED:tampered-receipt");

    OnboardReceipt t2 = r1;
    t2.sha256[0] = (t2.sha256[0] == '0') ? '1' : '0';
    CHECK(!verify_receipt(t2, &reason));
    CHECK(reason == "RED:tampered-receipt");

    OnboardReceipt t3 = r1;
    t3.n_layers += 1u;
    CHECK(!verify_receipt(t3, &reason));

    OnboardReceipt t4 = r1;
    t4.known_capabilities.push_back("tampered");
    CHECK(!verify_receipt(t4, &reason));

    // Ambiguous bytes + structured metadata is rejected.
    OnboardInput in;
    in.source = OnboardInput::Source::DescriptorBytes;
    in.metadata = m;
    in.descriptor_bytes = make_acme_descriptor();
    OnboardReceipt amb = onboard(in, req, budget, OnboardingRegistry::builtin());
    CHECK(amb.code == Code::AmbiguousInput);
    CHECK(amb.reason == "RED:ambiguous-input");

    // Invalid arguments.
    OnboardReceipt inv_limits = onboard_metadata(
            m, req, budget, OnboardingRegistry::builtin(),
            [] {
                OnboardOptions o;
                o.limits.max_kv_entries = 0u;
                return o;
            }());
    CHECK(inv_limits.code == Code::InvalidArgument);
    CHECK(contains(inv_limits.reason, "RED:"));
}

// ---------------------------------------------------------------------------
// 13. Matched known-arch vs unseen fallback controls
// ---------------------------------------------------------------------------

void test_matched_controls() {
    std::printf("[SECTION] matched_controls\n");

    const ResourceBudget budget = sufficient_budget();
    const CapabilityRequest full_req = [] {
        CapabilityRequest r;
        r.requested_loops = 3u;
        r.requested_hops = 3u;
        r.require_kv_shared = true;
        return r;
    }();
    const CapabilityRequest baseline_req;

    ModelMetadata known = base_metadata("llama");
    known.template_family = "llama3";
    ModelMetadata unseen = base_metadata("acme-newwave");
    unseen.template_family = "chatml";

    OnboardReceipt known_r =
            onboard_metadata(known, full_req, budget,
                             OnboardingRegistry::builtin());
    OnboardReceipt unseen_base =
            onboard_metadata(unseen, baseline_req, budget,
                             OnboardingRegistry::builtin());
    OnboardReceipt unseen_full =
            onboard_metadata(unseen, full_req, budget,
                             OnboardingRegistry::builtin());

    CHECK(known_r.ok());
    CHECK(unseen_base.ok());
    CHECK(!unseen_full.ok());
    CHECK(unseen_full.code == Code::UnsupportedLoop);

    CHECK(known_r.known_arch && !known_r.generic_fallback);
    CHECK(!unseen_base.known_arch && unseen_base.generic_fallback);
    CHECK(known_r.loop_supported && known_r.hop_supported);
    CHECK(!unseen_base.loop_supported && !unseen_base.hop_supported);
    CHECK(known_r.effective_loops == 3u && known_r.effective_hops == 3u);
    CHECK(unseen_base.effective_loops == 1u &&
          unseen_base.effective_hops == 1u);
    CHECK(unseen_base.generic_fallback);
    CHECK(has_value(unseen_base.limitations, "NODATA:generic-fallback"));
    CHECK(!has_value(known_r.limitations, "NODATA:generic-fallback"));

    OnboardingRegistry extended(true);
    std::string why;
    ArchPlugin plugin = make_acme_plugin();
    CHECK(extended.register_plugin(plugin, &why));
    OnboardReceipt unseen_enabled =
            onboard_metadata(unseen, full_req, budget, extended);
    CHECK_MSG(unseen_enabled.ok(), unseen_enabled.reason);
    CHECK(unseen_enabled.custom_plugin);
    CHECK(unseen_enabled.loop_supported && unseen_enabled.hop_supported);
    CHECK(unseen_enabled.effective_loops == 3u);
    CHECK(unseen_enabled.effective_hops == 3u);
    CHECK(has_value(unseen_enabled.known_capabilities, "hop-plan"));
    CHECK(unseen_enabled.canonical_json != known_r.canonical_json);
    CHECK(unseen_enabled.sha256 != known_r.sha256);
}

} // namespace

int main() {
    test_labels_sha_limits();
    test_known_arch_control();
    test_unseen_fallback_control();
    test_plugin_registration();
    test_plugin_validation();
    test_missing_critical_fields();
    test_malformed_and_bounds();
    test_descriptor_bytes_and_secrets();
    test_compatibility_failures();
    test_resource_and_hop_feasibility();
    test_hop_and_state_constraints();
    test_tamper_determinism_ambiguous();
    test_matched_controls();

    std::printf("test_model_onboarding: %d passed, %d failed\n",
                g_tr.passed, g_tr.failed);
    return g_tr.failed == 0 ? 0 : 1;
}
