// Clean-room C++17 unit test for cyber_llama::catalog::ModelCatalog.
// No network, GPU, llama/ggml dependency, or model file access: all fixtures
// are synthetic descriptors/metadata derived from the observed local GGUF
// inventory (plans/recon/R63-local-gguf-models-architecture-inventory.md).
//
// Compile:
//   g++ -std=c++17 -O2 -Wall -Wextra -Werror -Iinclude
//       tests/cyber/test_model_catalog.cpp src/cyber/model_catalog.cpp
//       -o /tmp/opencode/r109/test_model_catalog

#include "cyber_llama/model_catalog.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

namespace {

using namespace cyber_llama::catalog;

int g_passed = 0;
int g_failed = 0;

void check(bool cond, const char * expr, const char * file, int line,
           const std::string & msg = "") {
    if (cond) {
        ++g_passed;
    } else {
        ++g_failed;
        std::fprintf(stderr, "  [FAIL] %s:%d: %s%s%s\n",
                     file, line, expr,
                     msg.empty() ? "" : " -- ", msg.c_str());
    }
}

#define CHECK(expr) check((expr), #expr, __FILE__, __LINE__)
#define CHECK_MSG(expr, msg) check((expr), #expr, __FILE__, __LINE__, (msg))

bool starts_with(const std::string & s, const std::string & prefix) {
    return s.size() >= prefix.size() && s.compare(0, prefix.size(), prefix) == 0;
}

bool contains(const std::string & s, const std::string & needle) {
    return s.find(needle) != std::string::npos;
}

bool is_sha256_hex(const std::string & s) {
    if (s.size() != 64u) {
        return false;
    }
    for (char c : s) {
        const bool ok = (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f');
        if (!ok) {
            return false;
        }
    }
    return true;
}

std::vector<uint32_t> kv_vector_16() {
    return {0, 0, 8, 0, 0, 8, 0, 0, 8, 0, 8, 0, 8, 0, 8, 0};
}

std::vector<uint32_t> kv_vector_42() {
    std::vector<uint32_t> v(42u, 0u);
    v[12] = 8u;
    v[17] = 8u;
    v[24] = 8u;
    v[32] = 8u;
    return v;
}

std::string gemma4_pattern() {
    std::string p;
    for (int i = 0; i < 7; ++i) {
        p += "TTTTTF";
    }
    return p;
}

RawMetadata meta_lfm2() {
    RawMetadata m;
    m.architecture = "lfm2";
    m.name = "LiquidAI_LFM2.5 1.2B Instruct";
    m.size_label = "1.2B";
    m.file_type = 7;
    m.n_layer = 16;
    m.n_embd = 2048;
    m.n_head = 32;
    m.n_head_kv_per_layer = kv_vector_16();
    m.n_ctx = 128000;
    m.n_vocab = 65536;
    m.rope_freq_base = 1000000.0;
    m.rope_type = "neox";
    m.rope_dim = 64;
    m.shortconv_l_cache = 3;
    return m;
}

RawMetadata meta_nemotron_h() {
    RawMetadata m;
    m.architecture = "nemotron_h";
    m.file_type = 7;
    m.n_layer = 42;
    m.n_embd = 3136;
    m.n_head = 40;
    m.n_head_kv_per_layer = kv_vector_42();
    m.head_dim_k = 128;
    m.head_dim_v = 128;
    m.n_ctx = 1048576;
    m.n_vocab = 131072;
    m.rope_type = "none";
    m.rope_dim = 78;
    m.ssm_conv_kernel = 4;
    m.ssm_group_count = 8;
    m.ssm_inner_size = 7680;
    m.ssm_state_size = 128;
    m.ssm_dt_rank = 96;
    return m;
}

RawMetadata meta_gemma3() {
    RawMetadata m;
    m.architecture = "gemma3";
    m.name = "EssentialAI_rnj 1 Instruct";
    m.size_label = "8.3B";
    m.file_type = 15;
    m.n_layer = 32;
    m.n_embd = 4096;
    m.n_head = 32;
    m.n_head_kv = 8;
    m.head_dim_k = 128;
    m.head_dim_v = 128;
    m.n_ctx = 32768;
    m.n_vocab = 128256;
    m.rope_freq_base = 10000.0;
    m.rope_type = "neox";
    m.rope_dim = 128;
    m.final_logit_softcap = 30.0;
    return m;
}

RawMetadata meta_gemma4() {
    RawMetadata m;
    m.architecture = "gemma4";
    m.file_type = 15;
    m.n_layer = 42;
    m.n_embd = 2560;
    m.n_head = 8;
    m.n_head_kv = 2;
    m.head_dim_k = 512;
    m.head_dim_v = 512;
    m.head_dim_k_swa = 256;
    m.head_dim_v_swa = 256;
    m.n_ctx = 131072;
    m.n_vocab = 262144;
    m.rope_freq_base = 1000000.0;
    m.rope_type = "neox";
    m.rope_dim = 512;
    m.final_logit_softcap = 30.0;
    m.n_embd_per_layer = 256;
    m.swa_window = 512;
    m.swa_pattern = gemma4_pattern();
    m.shared_kv_layers = 18;
    return m;
}

RawMetadata meta_qwen35() {
    RawMetadata m;
    m.architecture = "qwen35";
    m.name = "Qwen_Qwen3.5 9B";
    m.size_label = "9B";
    m.file_type = 15;
    m.n_layer = 32;
    m.n_embd = 4096;
    m.n_head = 16;
    m.n_head_kv = 4;
    m.head_dim_k = 256;
    m.head_dim_v = 256;
    m.n_ctx = 262144;
    m.n_vocab = 248320;
    m.rope_freq_base = 10000000.0;
    m.rope_type = "imrope";
    m.rope_dim = 64;
    m.full_attention_interval = 4;
    m.ssm_conv_kernel = 4;
    m.ssm_group_count = 16;
    m.ssm_inner_size = 4096;
    m.ssm_state_size = 128;
    m.ssm_dt_rank = 32;
    return m;
}

RawMetadata meta_unseen_complete() {
    RawMetadata m;
    m.architecture = "acme_moe_v2";
    m.name = "Acme MoE v2";
    m.size_label = "3B";
    m.file_type = 15;
    m.n_layer = 12;
    m.n_embd = 768;
    m.n_head = 12;
    m.n_head_kv = 4;
    m.n_ctx = 8192;
    m.n_vocab = 32000;
    m.rope_freq_base = 10000.0;
    m.rope_type = "neox";
    m.rope_dim = 64;
    m.expert_count = 8;
    m.expert_used_count = 2;
    return m;
}

void test_sha_and_quant() {
    CHECK(sha256_hex(std::string()) ==
          "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
    CHECK(sha256_hex(std::string("abc")) ==
          "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
    CHECK(is_sha256_hex(sha256_hex(std::string("cyber-llama"))));

    CHECK(quantization_name_from_file_type(7) != nullptr);
    CHECK(std::string(quantization_name_from_file_type(7)) == "Q8_0");
    CHECK(quantization_name_from_file_type(15) != nullptr);
    CHECK(std::string(quantization_name_from_file_type(15)) == "Q4_K_M");
    CHECK(quantization_name_from_file_type(999) == nullptr);
    CHECK(file_type_from_quantization("q4_k_m") == 15);
    CHECK(file_type_from_quantization("Q8_0") == 7);
    CHECK(file_type_from_quantization("not-a-quant") == -1);
    CHECK(quantization_tag_supported("Q4_K_M"));
    CHECK(quantization_tag_supported("f32"));
    CHECK(!quantization_tag_supported("Q9_ZZ"));
    CHECK(normalize_arch_token("  LFM2.5  ") == "lfm2.5");
}

void test_builtin_catalog() {
    const ModelCatalog & cat = builtin_catalog();
    const std::vector<std::string> archs = cat.canonical_archs();
    CHECK(archs.size() == 5u);
    std::vector<std::string> expected = {"gemma3", "gemma4", "lfm2", "nemotron_h", "qwen35"};
    CHECK(archs == expected);
    for (const CatalogEntry & e : cat.entries()) {
        std::string reason;
        const CatalogStatus st = validate_descriptor(e.descriptor, &reason);
        CHECK_MSG(st == CatalogStatus::Ok, e.descriptor.arch + ": " + reason);
        CHECK(reason == "OK");
        CHECK(is_sha256_hex(e.descriptor.sha256));
        CHECK(e.descriptor.file_size_bytes > 0u);
        CHECK(!e.descriptor.source_path.empty());
    }

    // --- LFM2.5-1.2B ---
    const ModelDescriptor * lfm2 = lookup_builtin("lfm2");
    CHECK(lfm2 != nullptr);
    if (lfm2) {
        CHECK(lfm2->model_id == "LFM2.5-1.2B-Instruct-Q8_0");
        CHECK(lfm2->quantization == "Q8_0");
        CHECK(lfm2->file_type == 7);
        CHECK(lfm2->n_layer == 16u);
        CHECK(lfm2->n_embd == 2048u);
        CHECK(lfm2->n_head == 32u);
        CHECK(lfm2->n_head_kv == 8u);
        CHECK(lfm2->head_dim_k == 64u);
        CHECK(lfm2->n_ctx == 128000u);
        CHECK(lfm2->n_vocab == 65536u);
        CHECK(lfm2->n_head_kv_per_layer == kv_vector_16());
        CHECK(lfm2->n_kv_layers == 6u);
        CHECK(lfm2->n_attention_layers == 6u);
        CHECK(lfm2->n_recurrent_layers == 10u);
        CHECK(lfm2->shortconv_l_cache == 3u);
        CHECK(lfm2->recurrent_kind == RecurrentKind::ShortConv);
        CHECK(loopable(*lfm2));
        CHECK(hop_supported(*lfm2));
        CHECK(kv_shared(*lfm2));
        CHECK(!is_moe(*lfm2));
        CHECK(!is_ssm(*lfm2));
        CHECK(has_recurrent_state(*lfm2));
        CHECK(is_hybrid(*lfm2));
        CHECK(lfm2->loopable_ranges.size() == 1u);
        CHECK(lfm2->loopable_ranges[0].begin == 4u);
        CHECK(lfm2->loopable_ranges[0].end == 12u);
        CHECK(lfm2->max_loops == 8u);
        CHECK(lfm2->supports_heun_rk2);
        CHECK(lfm2->final_pass_state_commit);
    }
    CHECK(lookup_builtin("LFM2.5-1.2B") != nullptr);
    CHECK(lookup_builtin("  lfm2.5  ") == lookup_builtin("lfm2"));
    CHECK(lookup_builtin("lfm2-1.2b") == lookup_builtin("lfm2"));
    CHECK(lookup_builtin("no-such-model") == nullptr);

    // --- Nemotron-3-Nano-4B (nemotron_h) ---
    const ModelDescriptor * nem = lookup_builtin("nemotron-h");
    CHECK(nem != nullptr);
    if (nem) {
        CHECK(nem->arch == "nemotron_h");
        CHECK(nem->n_layer == 42u);
        CHECK(nem->n_embd == 3136u);
        CHECK(nem->n_head == 40u);
        CHECK(nem->n_head_kv == 8u);
        CHECK(nem->head_dim_k == 128u);
        CHECK(nem->n_ctx == 1048576u);
        CHECK(nem->n_vocab == 131072u);
        CHECK(nem->n_attention_layers == 4u);
        CHECK(nem->n_recurrent_layers == 21u);
        CHECK(nem->n_kv_layers == 4u);
        CHECK(nem->n_head_kv_per_layer == kv_vector_42());
        CHECK(nem->rope_type == "none");
        CHECK(nem->rope_dim == 78u);
        CHECK(nem->recurrent_kind == RecurrentKind::Mamba2);
        CHECK(nem->ssm_state_size == 128u);
        CHECK(nem->ssm_inner_size == 7680u);
        CHECK(nem->ssm_conv_kernel == 4u);
        CHECK(nem->ssm_group_count == 8u);
        CHECK(nem->ssm_dt_rank == 96u);
        CHECK(loopable(*nem));
        CHECK(kv_shared(*nem));
        CHECK(is_ssm(*nem));
        CHECK(is_hybrid(*nem));
        CHECK(!is_moe(*nem));
        CHECK(nem->loopable_ranges.size() == 1u);
        CHECK(nem->loopable_ranges[0].begin == 10u);
        CHECK(nem->loopable_ranges[0].end == 31u);
    }
    CHECK(lookup_builtin("nemotron-3-nano-4b") == lookup_builtin("nemotron_h"));
    CHECK(lookup_builtin("nemotron_h") != nullptr);

    // --- rnj-1 (gemma3) ---
    const ModelDescriptor * g3 = lookup_builtin("rnj-1");
    CHECK(g3 != nullptr);
    if (g3) {
        CHECK(g3->arch == "gemma3");
        CHECK(g3->model_id == "rnj-1-instruct-Q4_K_M");
        CHECK(g3->size_label == "8.3B");
        CHECK(g3->quantization == "Q4_K_M");
        CHECK(g3->file_type == 15);
        CHECK(g3->n_layer == 32u);
        CHECK(g3->n_embd == 4096u);
        CHECK(g3->n_head == 32u);
        CHECK(g3->n_head_kv == 8u);
        CHECK(g3->n_ctx == 32768u);
        CHECK(g3->n_vocab == 128256u);
        CHECK(g3->rope_type == "neox");
        CHECK(g3->rope_freq_base == 10000.0);
        CHECK(g3->final_logit_softcap == 30.0);
        CHECK(g3->swa_window == 0u);
        CHECK(g3->n_kv_layers == 32u);
        CHECK(g3->n_attention_layers == 32u);
        CHECK(g3->n_recurrent_layers == 0u);
        CHECK(g3->recurrent_kind == RecurrentKind::None);
        CHECK(loopable(*g3));
        CHECK(kv_shared(*g3));
        CHECK(!is_moe(*g3));
        CHECK(!is_ssm(*g3));
        CHECK(!has_recurrent_state(*g3));
        CHECK(!is_hybrid(*g3));
        CHECK(g3->loopable_ranges.size() == 1u);
        CHECK(g3->loopable_ranges[0].begin == 8u);
        CHECK(g3->loopable_ranges[0].end == 24u);
    }
    CHECK(lookup_builtin("gemma-3") == lookup_builtin("gemma3"));
    CHECK(lookup_builtin("rnj1") == lookup_builtin("gemma3"));

    // --- Gemma 4 E4B ---
    const ModelDescriptor * g4 = lookup_builtin("gemma4");
    CHECK(g4 != nullptr);
    if (g4) {
        CHECK(g4->model_id == "gemma-4-E4B-it-Q4_K_M");
        CHECK(g4->n_layer == 42u);
        CHECK(g4->n_embd == 2560u);
        CHECK(g4->n_head == 8u);
        CHECK(g4->n_head_kv == 2u);
        CHECK(g4->head_dim_k == 512u);
        CHECK(g4->head_dim_k_swa == 256u);
        CHECK(g4->n_ctx == 131072u);
        CHECK(g4->n_vocab == 262144u);
        CHECK(g4->final_logit_softcap == 30.0);
        CHECK(g4->n_embd_per_layer == 256u);
        CHECK(g4->swa_window == 512u);
        CHECK(g4->swa_pattern.size() == 42u);
        CHECK(g4->shared_kv_layers == 18u);
        CHECK(g4->n_kv_layers == 24u);
        CHECK(g4->n_attention_layers == 42u);
        CHECK(g4->layer_kv_reuse);
        CHECK(loopable(*g4));
        CHECK(kv_shared(*g4));
        CHECK(!is_moe(*g4));
        CHECK(!is_ssm(*g4));
        CHECK(g4->loopable_ranges.size() == 1u);
        CHECK(g4->loopable_ranges[0].begin == 10u);
        CHECK(g4->loopable_ranges[0].end == 31u);
    }
    CHECK(lookup_builtin("gemma-4-e4b") == lookup_builtin("gemma4"));

    // --- Qwen3.5-9B ---
    const ModelDescriptor * q35 = lookup_builtin("qwen3.5");
    CHECK(q35 != nullptr);
    if (q35) {
        CHECK(q35->arch == "qwen35");
        CHECK(q35->model_id == "Qwen3.5-9B-Q4_K_M");
        CHECK(q35->n_layer == 32u);
        CHECK(q35->n_embd == 4096u);
        CHECK(q35->n_head == 16u);
        CHECK(q35->n_head_kv == 4u);
        CHECK(q35->head_dim_k == 256u);
        CHECK(q35->n_ctx == 262144u);
        CHECK(q35->n_vocab == 248320u);
        CHECK(q35->rope_type == "imrope");
        CHECK(q35->rope_freq_base == 10000000.0);
        CHECK(q35->rope_dim == 64u);
        CHECK(q35->full_attention_interval == 4u);
        CHECK(q35->n_attention_layers == 8u);
        CHECK(q35->n_recurrent_layers == 24u);
        CHECK(q35->n_kv_layers == 8u);
        CHECK(q35->recurrent_kind == RecurrentKind::GatedDeltaNet);
        CHECK(q35->ssm_conv_kernel == 4u);
        CHECK(q35->ssm_group_count == 16u);
        CHECK(q35->ssm_inner_size == 4096u);
        CHECK(q35->ssm_state_size == 128u);
        CHECK(q35->ssm_dt_rank == 32u);
        CHECK(loopable(*q35));
        CHECK(kv_shared(*q35));
        CHECK(is_ssm(*q35));
        CHECK(is_hybrid(*q35));
        CHECK(!is_moe(*q35));
        CHECK(q35->loopable_ranges.size() == 1u);
        CHECK(q35->loopable_ranges[0].begin == 8u);
        CHECK(q35->loopable_ranges[0].end == 24u);
    }
    CHECK(lookup_builtin("qwen35-9b") == lookup_builtin("qwen35"));
    CHECK(lookup_builtin("Qwen3.5-9B") == lookup_builtin("qwen35"));

    // Shortcut APIs.
    CHECK(resolve_metadata(meta_lfm2()).status == CatalogStatus::Ok);
}

void test_windows_and_predicates() {
    const ModelDescriptor * lfm2 = lookup_builtin("lfm2");
    CHECK(lfm2 != nullptr);
    if (lfm2) {
        std::string reason;
        CHECK(validate_loop_window(*lfm2, 4u, 12u, &reason) == CatalogStatus::Ok);
        CHECK(reason == "OK");
        CHECK(validate_loop_window(*lfm2, 0u, 16u) == CatalogStatus::Ok);
        CHECK(validate_loop_window(*lfm2, 12u, 4u) == CatalogStatus::InvalidArgument);
        CHECK(starts_with([&] {
            std::string r;
            validate_loop_window(*lfm2, 12u, 4u, &r);
            return r;
        }(), "NODATA:loop-core-bounds-invalid"));
        CHECK(validate_loop_window(*lfm2, 0u, 17u) == CatalogStatus::InvalidArgument);

        CHECK(hop_window_valid(*lfm2, 4u, 12u, true, false));
        CHECK(hop_window_valid(*lfm2, 0u, 16u, false, true));
        CHECK(hop_window_valid(*lfm2, 0u, 16u, false, false));
        CHECK(!hop_window_valid(*lfm2, 4u, 12u, true, true));
        CHECK(!hop_window_valid(*lfm2, 5u, 5u, false, false));
        CHECK(!hop_window_valid(*lfm2, 0u, 17u, false, false));
        CHECK(validate_hop_window(*lfm2, 4u, 12u, true, true) == CatalogStatus::InvalidArgument);
        CHECK(validate_hop_window(*lfm2, 0u, 17u) == CatalogStatus::InvalidArgument);
        CHECK(hop_window_valid(*lfm2, 1u, 2u, false, false));
    }
    CHECK(default_core_window(16u).begin == 4u);
    CHECK(default_core_window(16u).end == 12u);
    CHECK(default_core_window(4u).begin == 1u);
    CHECK(default_core_window(4u).end == 3u);
    CHECK(default_core_window(3u).begin == 0u);
    CHECK(default_core_window(3u).end == 0u);

    // Gemma4 window validation (0..42).
    const ModelDescriptor * g4 = lookup_builtin("gemma4");
    if (g4) {
        CHECK(validate_hop_window(*g4, 10u, 31u, true, false) == CatalogStatus::Ok);
        CHECK(validate_hop_window(*g4, 0u, 43u) == CatalogStatus::InvalidArgument);
    }
}

void test_metadata_resolution() {
    // Observed metadata matches built-ins (all capability fields validated).
    struct Case {
        const char * arch;
        RawMetadata meta;
    };
    const Case cases[] = {
        {"lfm2", meta_lfm2()},
        {"nemotron_h", meta_nemotron_h()},
        {"gemma3", meta_gemma3()},
        {"gemma4", meta_gemma4()},
        {"qwen35", meta_qwen35()},
    };
    for (const Case & c : cases) {
        const Resolution r = resolve_metadata(c.meta);
        CHECK_MSG(r.status == CatalogStatus::Ok, std::string(c.arch) + ": " + r.reason);
        CHECK(r.reason == "OK");
        CHECK(r.matched_builtin);
        CHECK(!r.generic_fallback);
        CHECK(r.descriptor.arch == c.arch);
        const ModelDescriptor * base = lookup_builtin(c.arch);
        CHECK(base != nullptr);
        if (base) {
            CHECK(r.descriptor.n_layer == base->n_layer);
            CHECK(r.descriptor.n_embd == base->n_embd);
            CHECK(r.descriptor.sha256 == base->sha256);
            CHECK(descriptor_sha256(r.descriptor) == descriptor_sha256(*base));
        }
    }

    // Missing fields are filled from the built-in entry.
    {
        RawMetadata m;
        m.architecture = " gemma3 ";
        const Resolution r = resolve_metadata(m);
        CHECK(r.status == CatalogStatus::Ok);
        CHECK(r.matched_builtin);
        CHECK(r.descriptor.n_layer == 32u);
        CHECK(r.descriptor.quantization == "Q4_K_M");
    }

    // Provenance overrides are accepted without changing capabilities.
    {
        RawMetadata m = meta_lfm2();
        m.source_path = "/tmp/opencode/r109/fake.gguf";
        m.file_size_bytes = 123u;
        m.sha256 = sha256_hex(std::string("fixture"));
        const Resolution r = resolve_metadata(m);
        CHECK(r.status == CatalogStatus::Ok);
        CHECK(r.descriptor.source_path == "/tmp/opencode/r109/fake.gguf");
        CHECK(r.descriptor.file_size_bytes == 123u);
        CHECK(r.descriptor.sha256 == m.sha256.value());
    }

    // Known-arch conflicts fail closed with typed NODATA.
    {
        RawMetadata m = meta_lfm2();
        m.n_layer = 8;
        m.n_head_kv_per_layer.clear();
        const Resolution r = resolve_metadata(m);
        CHECK(r.status == CatalogStatus::MetadataConflict);
        CHECK(starts_with(r.reason, "NODATA:"));
        CHECK(contains(r.reason, "metadata-mismatch:n-layer"));
    }
    {
        RawMetadata m = meta_lfm2();
        m.file_type = 15;
        const Resolution r = resolve_metadata(m);
        CHECK(r.status == CatalogStatus::MetadataConflict);
        CHECK(starts_with(r.reason, "NODATA:"));
        CHECK(contains(r.reason, "metadata-mismatch"));
    }
    {
        RawMetadata m = meta_lfm2();
        m.n_head_kv_per_layer.pop_back();
        const Resolution r = resolve_metadata(m);
        CHECK(r.status == CatalogStatus::MalformedDescriptor);
        CHECK(contains(r.reason, "n-head-kv-per-layer-size"));
    }
    {
        RawMetadata m = meta_lfm2();
        m.quantization = "Q9_ZZ";
        const Resolution r = resolve_metadata(m);
        CHECK(r.status == CatalogStatus::UnsupportedQuantization);
        CHECK(starts_with(r.reason, "NODATA:"));
        CHECK(contains(r.reason, "unsupported-quantization"));
    }
    {
        RawMetadata m = meta_lfm2();
        m.file_type = 999;
        const Resolution r = resolve_metadata(m);
        CHECK(r.status == CatalogStatus::UnsupportedQuantization);
        CHECK(contains(r.reason, "unsupported-file-type"));
    }
    {
        RawMetadata m;
        const Resolution r = resolve_metadata(m);
        CHECK(r.status == CatalogStatus::InvalidArgument);
        CHECK(contains(r.reason, "missing-architecture"));
    }
    {
        RawMetadata m = meta_lfm2();
        m.sha256 = "xyz";
        const Resolution r = resolve_metadata(m);
        CHECK(r.status == CatalogStatus::MalformedDescriptor);
        CHECK(contains(r.reason, "invalid-sha256"));
    }
    {
        RawMetadata m = meta_lfm2();
        m.n_head_kv = 8; // scalar + array must agree
        const Resolution r = resolve_metadata(m);
        CHECK(r.status == CatalogStatus::Ok);
    }
    {
        RawMetadata m = meta_lfm2();
        m.n_head_kv = 4; // scalar conflicts with array max 8
        const Resolution r = resolve_metadata(m);
        CHECK(r.status == CatalogStatus::MalformedDescriptor);
        CHECK(contains(r.reason, "n-head-kv-layer-mismatch"));
    }

    // The raw metadata for observed models resolves without n_vocab in some
    // GGUF files only because built-ins carry the tokenizer-list length.
    {
        RawMetadata m = meta_gemma4();
        m.n_vocab.reset();
        const Resolution r = resolve_metadata(m);
        CHECK(r.status == CatalogStatus::Ok);
        CHECK(r.descriptor.n_vocab == 262144u);
    }
}

void test_unseen_fallback_and_failures() {
    {
        const RawMetadata m = meta_unseen_complete();
        const Resolution r = resolve_metadata(m);
        CHECK_MSG(r.status == CatalogStatus::Ok, r.reason);
        CHECK(r.reason == "OK");
        CHECK(!r.matched_builtin);
        CHECK(r.generic_fallback);
        CHECK(r.descriptor.arch == "acme_moe_v2");
        CHECK(r.descriptor.model_id == "Acme MoE v2");
        CHECK(r.descriptor.quantization == "Q4_K_M");
        CHECK(r.descriptor.file_type == 15);
        CHECK(r.descriptor.n_layer == 12u);
        CHECK(r.descriptor.n_embd == 768u);
        CHECK(r.descriptor.n_head == 12u);
        CHECK(r.descriptor.n_head_kv == 4u);
        CHECK(r.descriptor.head_dim_k == 64u);
        CHECK(r.descriptor.head_dim_v == 64u);
        CHECK(r.descriptor.n_ctx == 8192u);
        CHECK(r.descriptor.n_vocab == 32000u);
        CHECK(r.descriptor.is_moe);
        CHECK(r.descriptor.n_expert == 8u);
        CHECK(r.descriptor.n_expert_used == 2u);
        CHECK(is_moe(r.descriptor));
        CHECK(!loopable(r.descriptor));
        CHECK(!hop_supported(r.descriptor));
        CHECK(!kv_shared(r.descriptor));
        CHECK(!is_ssm(r.descriptor));
        CHECK(!has_recurrent_state(r.descriptor));
        CHECK(!is_hybrid(r.descriptor));
        CHECK(r.descriptor.loop_kv_sharing == KvSharing::Unknown);
        CHECK(r.descriptor.generic_fallback);

        std::string reason;
        CHECK(validate_loop_window(r.descriptor, 0u, 12u, &reason) == CatalogStatus::UnsupportedLoop);
        CHECK(starts_with(reason, "NODATA:"));
        CHECK(validate_hop_window(r.descriptor, 0u, 12u, false, false, &reason) ==
              CatalogStatus::UnsupportedHop);
        CHECK(starts_with(reason, "NODATA:"));
        CHECK(validate_descriptor(r.descriptor) == CatalogStatus::Ok);

        const std::string json = descriptor_canonical_json(r.descriptor);
        CHECK(starts_with(json, "{"));
        CHECK(contains(json, "\"arch\":\"acme_moe_v2\""));
        CHECK(contains(json, "\"generic_fallback\":true"));
        CHECK(contains(json, "\"source_path\":\"NODATA:not-observed\""));
        CHECK(contains(json, "\"sha256\":\"NODATA:not-observed\""));
        CHECK(descriptor_sha256(r.descriptor) == descriptor_sha256(r.descriptor));
        CHECK(is_sha256_hex(descriptor_sha256(r.descriptor)));
    }

    // Unseen SSM-like model from metadata only.
    {
        RawMetadata m = meta_unseen_complete();
        m.architecture = "acme_ssm";
        m.expert_count.reset();
        m.expert_used_count.reset();
        m.ssm_conv_kernel = 4;
        m.ssm_state_size = 64;
        m.ssm_inner_size = 1024;
        m.ssm_group_count = 4;
        m.ssm_dt_rank = 16;
        const Resolution r = resolve_metadata(m);
        CHECK(r.status == CatalogStatus::Ok);
        CHECK(r.generic_fallback);
        CHECK(r.descriptor.recurrent_kind == RecurrentKind::UnknownRecurrent);
        CHECK(is_ssm(r.descriptor));
        CHECK(has_recurrent_state(r.descriptor));
        CHECK(!is_moe(r.descriptor));
        CHECK(!loopable(r.descriptor));
    }

    // Missing required geometry/quantization => typed NODATA.
    {
        RawMetadata m = meta_unseen_complete();
        m.n_embd.reset();
        const Resolution r = resolve_metadata(m);
        CHECK(r.status == CatalogStatus::InsufficientMetadata);
        CHECK(starts_with(r.reason, "NODATA:"));
        CHECK(contains(r.reason, "missing-n-embd"));
    }
    {
        RawMetadata m = meta_unseen_complete();
        m.file_type.reset();
        const Resolution r = resolve_metadata(m);
        CHECK(r.status == CatalogStatus::InsufficientMetadata);
        CHECK(contains(r.reason, "missing-quantization"));
    }
    {
        RawMetadata m = meta_unseen_complete();
        m.n_embd = 100u;
        m.n_head = 3u;
        m.n_head_kv = 2u;
        m.head_dim_k.reset();
        m.rope_dim.reset();
        const Resolution r = resolve_metadata(m);
        CHECK(r.status == CatalogStatus::MalformedDescriptor);
        CHECK(contains(r.reason, "non-integer-head-dim"));
    }
    {
        RawMetadata m = meta_unseen_complete();
        m.n_head_kv = 99u;
        const Resolution r = resolve_metadata(m);
        CHECK(r.status == CatalogStatus::MalformedDescriptor);
        CHECK(contains(r.reason, "n-head-kv-exceeds-heads"));
    }
    {
        RawMetadata m = meta_unseen_complete();
        m.swa_window = 128u;
        m.swa_pattern = "TTF";
        const Resolution r = resolve_metadata(m);
        CHECK(r.status == CatalogStatus::MalformedDescriptor);
        CHECK(contains(r.reason, "swa-pattern-size"));
    }
    {
        RawMetadata m = meta_unseen_complete();
        m.expert_used_count = 99u;
        const Resolution r = resolve_metadata(m);
        CHECK(r.status == CatalogStatus::MalformedDescriptor);
        CHECK(contains(r.reason, "expert-used-exceeds-count"));
    }
    {
        RawMetadata m = meta_unseen_complete();
        m.n_head_kv_per_layer = {1, 2, 3};
        const Resolution r = resolve_metadata(m);
        CHECK(r.status == CatalogStatus::MalformedDescriptor);
        CHECK(contains(r.reason, "n-head-kv-per-layer-size"));
    }
    {
        RawMetadata m = meta_unseen_complete();
        m.quantization = "Q9_ZZ";
        const Resolution r = resolve_metadata(m);
        CHECK(r.status == CatalogStatus::UnsupportedQuantization);
        CHECK(contains(r.reason, "unsupported-quantization"));
    }
    {
        RawMetadata m = meta_unseen_complete();
        m.sha256 = std::string(63u, 'a');
        const Resolution r = resolve_metadata(m);
        CHECK(r.status == CatalogStatus::MalformedDescriptor);
        CHECK(contains(r.reason, "invalid-sha256"));
    }
}

void test_synthetic_descriptor_validation() {
    const ModelDescriptor * base = lookup_builtin("lfm2");
    CHECK(base != nullptr);
    if (!base) {
        return;
    }
    {
        ModelDescriptor d = *base;
        std::string reason;
        CHECK(validate_descriptor(d, &reason) == CatalogStatus::Ok);
        CHECK(reason == "OK");
    }
    {
        ModelDescriptor d = *base;
        d.n_embd = 0;
        std::string reason;
        CHECK(validate_descriptor(d, &reason) == CatalogStatus::MalformedDescriptor);
        CHECK(contains(reason, "missing-n-embd"));
    }
    {
        ModelDescriptor d = *base;
        d.quantization = "Q9_ZZ";
        std::string reason;
        CHECK(validate_descriptor(d, &reason) == CatalogStatus::UnsupportedQuantization);
        CHECK(contains(reason, "unsupported-quantization"));
    }
    {
        ModelDescriptor d = *base;
        d.quantization = "Q8_0";
        d.file_type = 15;
        std::string reason;
        CHECK(validate_descriptor(d, &reason) == CatalogStatus::MalformedDescriptor);
        CHECK(contains(reason, "quantization-file-type-mismatch"));
    }
    {
        ModelDescriptor d = *base;
        d.n_layer = 3;
        d.n_kv_layers = 1;
        d.n_attention_layers = 1;
        d.n_recurrent_layers = 2;
        d.n_head_kv_per_layer.clear();
        std::string reason;
        CHECK(validate_descriptor(d, &reason) == CatalogStatus::MalformedDescriptor);
        CHECK(contains(reason, "loop-requires-4-layers"));
    }
    {
        ModelDescriptor d = *base;
        LayerRange r;
        r.begin = 3;
        r.end = 5;
        d.loopable_ranges.insert(d.loopable_ranges.begin(), r);
        std::string reason;
        CHECK(validate_descriptor(d, &reason) == CatalogStatus::MalformedDescriptor);
        CHECK(contains(reason, "overlapping-or-unsorted-loop-ranges"));
    }
    {
        ModelDescriptor d = *base;
        d.hop_min_window_layers = 0;
        std::string reason;
        CHECK(validate_descriptor(d, &reason) == CatalogStatus::MalformedDescriptor);
        CHECK(contains(reason, "invalid-hop-window-range"));
    }
    {
        ModelDescriptor d = *base;
        d.loop_kv_sharing = KvSharing::Unknown;
        std::string reason;
        CHECK(validate_descriptor(d, &reason) == CatalogStatus::MalformedDescriptor);
        CHECK(contains(reason, "loop-kv-sharing-unknown"));
    }
    {
        ModelDescriptor d = *base;
        d.sha256 = "abc";
        std::string reason;
        CHECK(validate_descriptor(d, &reason) == CatalogStatus::MalformedDescriptor);
        CHECK(contains(reason, "invalid-sha256"));
    }
    {
        ModelDescriptor d = *base;
        d.arch.clear();
        std::string reason;
        CHECK(validate_descriptor(d, &reason) == CatalogStatus::InvalidArgument);
        CHECK(contains(reason, "missing-architecture"));
    }
    {
        ModelDescriptor d = *base;
        d.is_moe = true;
        d.n_expert = 0;
        std::string reason;
        CHECK(validate_descriptor(d, &reason) == CatalogStatus::MalformedDescriptor);
        CHECK(contains(reason, "missing-expert-count"));
    }
}

void test_extension_and_determinism() {
    const std::string base_json = builtin_catalog().canonical_json();
    const std::string base_digest = builtin_catalog().sha256_digest();
    CHECK(is_sha256_hex(base_digest));
    CHECK(builtin_catalog().sha256_digest() == base_digest);
    CHECK(builtin_catalog().canonical_json() == base_json);
    CHECK(contains(base_json, "\"arch\":\"lfm2\""));
    CHECK(contains(base_json, "\"arch\":\"gemma3\""));
    CHECK(contains(base_json, "\"arch\":\"qwen35\""));
    CHECK(ModelCatalog::with_builtins().sha256_digest() == base_digest);

    ModelCatalog ext = ModelCatalog::with_builtins();
    std::string reason;
    CHECK(ext.add_alias("my-lfm", "lfm2", &reason) == CatalogStatus::Ok);
    CHECK(reason == "OK");
    CHECK(ext.find("my-lfm") == ext.find("lfm2"));
    const std::vector<std::string> al = ext.aliases_for("lfm2");
    CHECK(!al.empty());
    CHECK(std::find(al.begin(), al.end(), "my-lfm") != al.end());
    CHECK(ext.add_alias("my-lfm", "gemma3", &reason) == CatalogStatus::DuplicateRegistration);
    CHECK(starts_with(reason, "NODATA:"));
    CHECK(ext.add_alias("orphan", "does-not-exist", &reason) == CatalogStatus::UnknownArchitecture);
    CHECK(starts_with(reason, "NODATA:"));
    CHECK(ext.add_alias("", "lfm2", &reason) == CatalogStatus::InvalidArgument);

    // Register a new synthetic architecture and an alias.
    const ModelDescriptor * lfm2 = lookup_builtin("lfm2");
    CHECK(lfm2 != nullptr);
    if (lfm2) {
        ModelDescriptor custom = *lfm2;
        custom.arch = "acme_dense";
        custom.model_id = "acme-dense-test";
        custom.model_name = "Acme Dense Test";
        custom.source_path.clear();
        custom.file_size_bytes = 0;
        custom.sha256.clear();
        CHECK(ext.add_model(custom, {"acme", "acme-dense"}, &reason) == CatalogStatus::Ok);
        CHECK(reason == "OK");
        CHECK(ext.find("acme") != nullptr);
        CHECK(ext.find("acme")->arch == "acme_dense");
        CHECK(ext.canonical_archs().size() == 6u);
        CHECK(ext.sha256_digest() != base_digest);
        CHECK(ext.add_model(custom, {}, &reason) == CatalogStatus::DuplicateRegistration);
        CHECK(contains(reason, "duplicate-arch"));
        CHECK(ext.add_model(custom, {"acme"}, &reason) == CatalogStatus::DuplicateRegistration);

        ModelDescriptor other = custom;
        other.arch = "acme_dense_2";
        other.model_id = "acme-dense-2";
        CHECK(ext.add_model(other, {"acme"}, &reason) == CatalogStatus::DuplicateRegistration);
        CHECK(starts_with(reason, "NODATA:"));
        CHECK(ext.add_model(other, {"acme2"}, &reason) == CatalogStatus::Ok);
        CHECK(ext.canonical_archs().size() == 7u);
        CHECK(ext.find("acme2") != nullptr);
        CHECK(ext.find("acme2")->arch == "acme_dense_2");
    }

    // Order-independent canonical output.
    ModelCatalog a;
    ModelCatalog b;
    std::string r;
    const ModelDescriptor * q35 = lookup_builtin("qwen35");
    const ModelDescriptor * g4 = lookup_builtin("gemma4");
    CHECK(q35 != nullptr && g4 != nullptr);
    if (q35 && g4) {
        ModelDescriptor dq = *q35;
        dq.sha256.clear();
        dq.source_path.clear();
        ModelDescriptor dg = *g4;
        dg.sha256.clear();
        dg.source_path.clear();
        CHECK(a.add_model(dq, {"qwen-alias"}, &r) == CatalogStatus::Ok);
        CHECK(a.add_model(dg, {}, &r) == CatalogStatus::Ok);
        CHECK(b.add_model(dg, {}, &r) == CatalogStatus::Ok);
        CHECK(b.add_model(dq, {"qwen-alias"}, &r) == CatalogStatus::Ok);
        CHECK(a.canonical_json() == b.canonical_json());
        CHECK(a.sha256_digest() == b.sha256_digest());
    }

    // Descriptor digest is deterministic and sensitive to field changes.
    if (lfm2) {
        const std::string j1 = descriptor_canonical_json(*lfm2);
        const std::string j2 = descriptor_canonical_json(*lfm2);
        CHECK(j1 == j2);
        ModelDescriptor changed = *lfm2;
        changed.n_ctx += 1u;
        CHECK(descriptor_canonical_json(changed) != j1);
        CHECK(descriptor_sha256(changed) != descriptor_sha256(*lfm2));
    }

    // Built-in lookup by extension alias.
    CHECK(ext.find("LFM2") == ext.find("lfm2"));

    // Typed status reason strings.
    CHECK(std::string(catalog_status_reason(CatalogStatus::Ok)) == "OK");
    CHECK(starts_with(catalog_status_reason(CatalogStatus::MalformedDescriptor), "NODATA:"));
    CHECK(starts_with(catalog_status_reason(CatalogStatus::UnsupportedLoop), "NODATA:"));
    CHECK(starts_with(catalog_status_reason(CatalogStatus::UnsupportedHop), "NODATA:"));
    CHECK(starts_with(catalog_status_reason(CatalogStatus::UnsupportedQuantization), "NODATA:"));
    CHECK(std::string(catalog_status_name(CatalogStatus::Ok)) == "ok");
    CHECK(std::string(recurrent_kind_name(RecurrentKind::Mamba2)) == "mamba2");
    CHECK(std::string(kv_sharing_name(KvSharing::Shared)) == "shared");
}

} // namespace

int main() {
    test_sha_and_quant();
    test_builtin_catalog();
    test_windows_and_predicates();
    test_metadata_resolution();
    test_unseen_fallback_and_failures();
    test_synthetic_descriptor_validation();
    test_extension_and_determinism();

    std::printf("test_model_catalog: %d passed, %d failed\n", g_passed, g_failed);
    return g_failed == 0 ? 0 : 1;
}
