// Clean-room C++17 unit suite for cyber_llama::registry runtime model
// resolution pipeline (R142 prototype). Zero external test framework.
//
// Fixtures are explicitly labeled:
//   [SYNTHETIC]  in-memory/file GGUF bytes and explicit metadata descriptors
//   [PROBE]      optional bounded read-only probe of one local GGUF file
//
// Compile:
//   g++ -std=c++17 -O2 -Wall -Wextra -Werror -Iinclude
//       tests/cyber/test_model_registry_runtime.cpp
//       src/cyber/model_registry_runtime.cpp src/cyber/gguf_probe.cpp
//       src/cyber/model_catalog.cpp src/cyber/dynamic_arch.cpp
//       src/cyber/resource_planner.cpp src/cyber/hop_compiler.cpp
//       -o /tmp/opencode/r142/test_model_registry_runtime

#include "cyber_llama/model_registry_runtime.hpp"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <unistd.h>
#include <vector>

namespace {

using namespace cyber_llama;
using registry::CacheDisposition;
using registry::ModelRegistryRuntime;
using registry::ResolutionReceipt;
using registry::RuntimePolicy;
using registry::RuntimeRequest;
using registry::RuntimeResolverOptions;
using registry::RuntimeResult;
using registry::RuntimeStatus;

constexpr uint64_t kMiB = 1024ULL * 1024ULL;
constexpr uint64_t kGiB = 1024ULL * kMiB;

int g_passed = 0;
int g_failed = 0;

void check(bool cond, const char * expr, const char * file, int line,
           const std::string & msg = "") {
    if (cond) {
        ++g_passed;
    } else {
        ++g_failed;
        std::fprintf(stderr, "  [FAIL] %s:%d: %s%s%s\n", file, line, expr,
                     msg.empty() ? "" : " -- ", msg.c_str());
    }
}

#define CHECK(expr) check((expr), #expr, __FILE__, __LINE__)
#define CHECK_MSG(expr, msg) check((expr), #expr, __FILE__, __LINE__, (msg))

bool contains(const std::string & hay, const std::string & needle) {
    return hay.find(needle) != std::string::npos;
}

bool starts_with(const std::string & s, const std::string & p) {
    return s.size() >= p.size() && s.compare(0, p.size(), p) == 0;
}

bool is_sha256_hex(const std::string & s) {
    if (s.size() != 64u) return false;
    for (char c : s) {
        const bool ok = (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f');
        if (!ok) return false;
    }
    return true;
}

// ---------------------------------------------------------------------------
// [SYNTHETIC] minimal GGUF fixture writer (header + metadata, 0 tensors)
// ---------------------------------------------------------------------------

struct Buf {
    std::vector<uint8_t> b;
    void raw(const void * p, size_t n) {
        if (n == 0) return;
        const uint8_t * c = static_cast<const uint8_t *>(p);
        b.insert(b.end(), c, c + n);
    }
    void u8(uint8_t v) { b.push_back(v); }
    void u32(uint32_t v) {
        for (unsigned i = 0; i < 4; ++i) {
            u8(static_cast<uint8_t>((v >> (8u * i)) & 0xffu));
        }
    }
    void u64(uint64_t v) {
        for (unsigned i = 0; i < 8; ++i) {
            u8(static_cast<uint8_t>((v >> (8u * i)) & 0xffu));
        }
    }
    void f32(float v) {
        uint32_t bits = 0;
        std::memcpy(&bits, &v, sizeof(bits));
        u32(bits);
    }
    void str(const std::string & s) {
        u64(s.size());
        raw(s.data(), s.size());
    }
};

struct Meta {
    Buf body;
    uint64_t count = 0;

    void key(const std::string & k) {
        body.str(k);
        ++count;
    }
    void add_str(const std::string & k, const std::string & v) {
        key(k);
        body.u32(8u); // String
        body.str(v);
    }
    void add_u32(const std::string & k, uint32_t v) {
        key(k);
        body.u32(4u); // UInt32
        body.u32(v);
    }
    void add_f32(const std::string & k, float v) {
        key(k);
        body.u32(6u); // Float32
        body.f32(v);
    }
};

std::vector<uint8_t> make_generic_gguf(uint32_t n_layer,
                                       const std::string & name) {
    // architecture acme_transformer, Q4_K_M (file_type 15), 8 layers default.
    Meta m;
    m.add_str("general.architecture", "acme_transformer");
    m.add_str("general.name", name);
    m.add_str("general.size_label", "tiny");
    m.add_u32("general.file_type", 15u); // Q4_K_M
    m.add_u32("acme_transformer.block_count", n_layer);
    m.add_u32("acme_transformer.embedding_length", 256u);
    m.add_u32("acme_transformer.attention.head_count", 4u);
    m.add_u32("acme_transformer.attention.head_count_kv", 2u);
    m.add_u32("acme_transformer.attention.key_length", 64u);
    m.add_u32("acme_transformer.attention.value_length", 64u);
    m.add_u32("acme_transformer.context_length", 4096u);
    m.add_u32("acme_transformer.vocab_size", 1024u);
    m.add_u32("acme_transformer.rope.dimension_count", 64u);
    m.add_f32("acme_transformer.rope.freq_base", 10000.0f);
    // Deliberately sensitive-looking raw metadata must never leak in receipts.
    m.add_str("tokenizer.chat_template", "SECRET_SENTINEL_NOT_IN_RECEIPT");

    Buf out;
    out.raw("GGUF", 4);
    out.u32(3u);        // version
    out.u64(0u);        // tensor count
    out.u64(m.count);   // metadata kv count
    out.raw(m.body.b.data(), m.body.b.size());
    return out.b;
}

bool write_file(const std::string & path, const std::vector<uint8_t> & bytes) {
    std::FILE * f = std::fopen(path.c_str(), "wb");
    if (f == nullptr) return false;
    const size_t wrote = bytes.empty()
            ? 0u
            : std::fwrite(bytes.data(), 1, bytes.size(), f);
    std::fclose(f);
    return wrote == bytes.size();
}

// ---------------------------------------------------------------------------
// [SYNTHETIC] explicit metadata descriptors
// ---------------------------------------------------------------------------

catalog::RawMetadata make_generic_meta() {
    catalog::RawMetadata m;
    m.architecture = "acme_transformer";
    m.name = "acme-tiny";
    m.size_label = "tiny";
    m.file_type = 15; // Q4_K_M
    m.n_layer = 8u;
    m.n_embd = 256u;
    m.n_head = 4u;
    m.n_head_kv = 2u;
    m.head_dim_k = 64u;
    m.head_dim_v = 64u;
    m.n_ctx = 4096u;
    m.n_vocab = 1024u;
    m.rope_freq_base = 10000.0;
    m.rope_dim = 64u;
    return m;
}

std::vector<uint32_t> kv_vector_16() {
    return {0, 0, 8, 0, 0, 8, 0, 0, 8, 0, 8, 0, 8, 0, 8, 0};
}

catalog::RawMetadata make_lfm2_meta() {
    catalog::RawMetadata m;
    m.architecture = "lfm2";
    m.name = "LiquidAI_LFM2.5 1.2B Instruct";
    m.size_label = "1.2B";
    m.file_type = 7; // Q8_0
    m.n_layer = 16u;
    m.n_embd = 2048u;
    m.n_head = 32u;
    m.n_head_kv_per_layer = kv_vector_16();
    m.n_ctx = 128000u;
    m.n_vocab = 65536u;
    m.rope_freq_base = 1000000.0;
    m.rope_type = "neox";
    m.rope_dim = 64u;
    m.shortconv_l_cache = 3u;
    return m;
}

plan::PlannerConfig make_planner_config() {
    plan::PlannerConfig cfg;
    cfg.quiet_start_hour = 21u; // inclusive
    cfg.quiet_end_hour = 9u;   // exclusive
    return cfg;
}

plan::MemorySnapshot make_memory(uint64_t free_bytes,
                                 uint64_t weights_bytes,
                                 bool known = true) {
    plan::MemorySnapshot mem;
    mem.known = known;
    mem.vram_free_bytes = free_bytes;
    mem.vram_total_bytes = free_bytes * 2u;
    mem.model_weights_bytes = weights_bytes;
    return mem;
}

RuntimeRequest make_request(const catalog::RawMetadata & meta) {
    RuntimeRequest req;
    req.metadata = meta;
    req.planner_config = make_planner_config();
    req.memory = make_memory(8ULL * kGiB, 128ULL * kMiB);
    req.policy.local_hour = 12u;
    req.slot.req_id = 1u;
    return req;
}

void check_receipt_wellformed(const ResolutionReceipt & r) {
    CHECK(is_sha256_hex(r.digest));
    CHECK(r.digest == registry::sha256_hex(r.canonical_json));
    CHECK(r.canonical_json == registry::canonical_json_for(r));
    CHECK(registry::verify_receipt(r));
    CHECK(contains(r.canonical_json, "\"schema\":\"cyber_llama.model_registry_runtime.v1\""));
    CHECK(!contains(r.canonical_json, "SECRET_SENTINEL_NOT_IN_RECEIPT"));
    CHECK(!contains(r.canonical_json, "tokenizer."));
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

void test_synthetic_gguf_pipeline() {
    std::printf("[TEST][SYNTHETIC] gguf_file_probe_pipeline\n");
    const std::string path = "/tmp/opencode/r142/r142_fixture_" +
                             std::to_string(static_cast<long long>(::getpid())) +
                             ".gguf";
    const std::vector<uint8_t> bytes = make_generic_gguf(8u, "acme-tiny");
    CHECK(write_file(path, bytes));

    ModelRegistryRuntime runtime;
    RuntimeRequest req = make_request(catalog::RawMetadata{});
    req.gguf_path = path;
    req.policy.max_context_tokens = 1024u;
    req.policy.max_slots = 2u;
    req.slot.prefix_hash = "pfx-synth";

    RuntimeResult out = runtime.resolve(req);
    CHECK_MSG(out.receipt.status == RuntimeStatus::Ok, out.receipt.reason);
    CHECK(out.receipt.reason == "OK");
    CHECK(out.cache == CacheDisposition::Miss);
    check_receipt_wellformed(out.receipt);

    CHECK(out.receipt.source_kind == "gguf-path");
    CHECK(out.receipt.probe_performed);
    CHECK(out.receipt.probe_bytes_consumed > 0u);
    CHECK(out.receipt.probe_bytes_consumed <= bytes.size());
    CHECK(out.receipt.file_size_bytes == bytes.size());
    CHECK(is_sha256_hex(out.receipt.probe_descriptor_sha256));
    CHECK(out.receipt.catalog_resolved);
    CHECK(!out.receipt.catalog_matched_builtin);
    CHECK(out.receipt.catalog_generic_fallback);
    CHECK(out.receipt.catalog_descriptor.arch == "acme_transformer");
    CHECK(out.receipt.catalog_descriptor.n_layer == 8u);
    CHECK(out.receipt.catalog_descriptor.n_embd == 256u);
    CHECK(out.receipt.catalog_descriptor.quantization == "Q4_K_M");
    CHECK(out.receipt.effective_context == 1024u);
    CHECK(out.receipt.effective_loops == 1u);
    CHECK(out.receipt.arch_resolved);
    CHECK(out.receipt.arch_generic_fallback);
    CHECK(!out.receipt.arch_known_family);
    CHECK(out.receipt.arch_type_name == "acme_transformer");
    CHECK(out.receipt.arch_loopable_layers == 0u);
    CHECK(!out.receipt.arch_loop_supported);
    CHECK(!out.receipt.arch_hop_support);
    CHECK(out.receipt.resource_planned);
    CHECK(out.receipt.admitted);
    CHECK(out.receipt.admission_reason == "OK");
    CHECK(out.receipt.parallel_cap >= 1u && out.receipt.parallel_cap <= 2u);
    CHECK(!out.receipt.hop_requested);
    CHECK(!out.receipt.has_hop_plan);

    // Deterministic fresh resolver => byte-identical canonical JSON/SHA.
    ModelRegistryRuntime runtime2;
    RuntimeResult again = runtime2.resolve(req);
    CHECK(again.receipt.status == RuntimeStatus::Ok);
    CHECK(again.receipt.canonical_json == out.receipt.canonical_json);
    CHECK(again.receipt.digest == out.receipt.digest);

    // Tamper detection.
    {
        ResolutionReceipt t = out.receipt;
        t.reason = "OK:tampered";
        CHECK(!registry::verify_receipt(t));
    }
    {
        ResolutionReceipt t = out.receipt;
        t.catalog_descriptor.n_layer = 9u;
        CHECK(!registry::verify_receipt(t));
    }
    {
        ResolutionReceipt t = out.receipt;
        t.canonical_json.push_back(' ');
        CHECK(!registry::verify_receipt(t));
    }
    {
        ResolutionReceipt t = out.receipt;
        t.digest[0] = (t.digest[0] == '0') ? '1' : '0';
        CHECK(!registry::verify_receipt(t));
    }

    // Bounded probe cap -> typed RED:truncated.
    {
        RuntimeRequest capped = req;
        capped.probe_limits.max_probe_bytes = 16u;
        RuntimeResult r = runtime.resolve(capped);
        CHECK(r.receipt.status == RuntimeStatus::ProbeRejected);
        CHECK(r.receipt.reason == "RED:truncated");
        CHECK(!r.receipt.probe_performed);
        check_receipt_wellformed(r.receipt);
    }

    // Malformed file -> RED:bad-magic.
    {
        const std::string bad = path + ".bad";
        CHECK(write_file(bad, {'N', 'O', 'T', 'G', 'G', 'U', 'F', 0}));
        RuntimeRequest br = req;
        br.gguf_path = bad;
        RuntimeResult r = runtime.resolve(br);
        CHECK(r.receipt.status == RuntimeStatus::ProbeRejected);
        CHECK(r.receipt.reason == "RED:bad-magic");
        check_receipt_wellformed(r.receipt);
        std::remove(bad.c_str());
    }

    // Absent path -> typed NODATA:file-absent.
    {
        RuntimeRequest ar = req;
        ar.gguf_path = "/tmp/opencode/r142/does_not_exist_" +
                       std::to_string(static_cast<long long>(::getpid())) +
                       ".gguf";
        RuntimeResult r = runtime.resolve(ar);
        CHECK(r.receipt.status == RuntimeStatus::ProbeRejected);
        CHECK(r.receipt.reason == "NODATA:file-absent");
        check_receipt_wellformed(r.receipt);
    }

    std::remove(path.c_str());
}

void test_real_local_gguf_probe_optional() {
    std::printf("[TEST][PROBE] optional_local_gguf_bounded_probe\n");
    const std::string path =
            "/home/mike/.lmstudio/models/lmstudio-community/"
            "LFM2.5-1.2B-Instruct-GGUF/LFM2.5-1.2B-Instruct-Q8_0.gguf";
    if (::access(path.c_str(), R_OK) != 0) {
        std::printf("  skip local GGUF probe: NODATA:file-absent (%s)\n", path.c_str());
        CHECK(true);
        return;
    }

    RuntimeRequest req = make_request(catalog::RawMetadata{});
    req.gguf_path = path;
    req.policy.max_context_tokens = 4096u;
    req.policy.max_slots = 4u;
    req.policy.loop_allowed = true;
    req.policy.requested_loops = 2u;
    req.policy.hop_allowed = true;
    req.policy.requested_hops = 2u;
    req.policy.include_hop_plan = true;
    req.memory = make_memory(8ULL * kGiB, 1246255456ULL);
    req.slot.prefix_hash = "pfx-probe";

    ModelRegistryRuntime runtime;
    RuntimeResult out = runtime.resolve(req);
    CHECK_MSG(out.receipt.status == RuntimeStatus::Ok,
              out.receipt.reason + " | " + out.receipt.canonical_json);
    if (out.receipt.status == RuntimeStatus::Ok) {
        check_receipt_wellformed(out.receipt);
        CHECK(out.receipt.probe_performed);
        CHECK(out.receipt.file_size_bytes == 1246255456ULL);
        CHECK(out.receipt.probe_bytes_consumed < 16ULL * kMiB);
        CHECK(out.receipt.catalog_matched_builtin);
        CHECK(!out.receipt.catalog_generic_fallback);
        CHECK(out.receipt.catalog_descriptor.arch == "lfm2");
        CHECK(out.receipt.catalog_descriptor.n_layer == 16u);
        CHECK(out.receipt.arch_known_family);
        CHECK(out.receipt.arch_family == "lfm2");
        CHECK(out.receipt.effective_context == 4096u);
        CHECK(out.receipt.effective_loops == 2u);
        CHECK(out.receipt.admitted);
        CHECK(out.receipt.parallel_cap >= 1u && out.receipt.parallel_cap <= 4u);
        CHECK(out.receipt.has_hop_plan);
        CHECK(out.receipt.hop_plan.status == hop_compiler::Status::Ok);
        CHECK(out.receipt.hop_plan.hop_count == 2u);
        CHECK(hop_compiler::verify_receipt(out.receipt.hop_plan));
        CHECK(registry::verify_receipt(out.receipt));
        std::printf("  [PROBE] real local GGUF: arch=%s layers=%u digest=%.16s...\n",
                    out.receipt.catalog_descriptor.arch.c_str(),
                    out.receipt.catalog_descriptor.n_layer,
                    out.receipt.digest.c_str());
    }
}

void test_explicit_known_lfm2_loops_hops() {
    std::printf("[TEST][SYNTHETIC] explicit_known_lfm2_loops_hops_receipt\n");
    RuntimeRequest req = make_request(make_lfm2_meta());
    req.policy.max_context_tokens = 4096u;
    req.policy.max_slots = 4u;
    req.policy.loop_allowed = true;
    req.policy.requested_loops = 4u;
    req.policy.hop_allowed = true;
    req.policy.requested_hops = 4u;
    req.policy.include_hop_plan = true;
    req.policy.local_hour = 12u;
    req.memory = make_memory(8ULL * kGiB, 1300ULL * kMiB);
    req.slot.prefix_hash = "pfx-lfm2";

    ModelRegistryRuntime runtime;
    RuntimeResult out = runtime.resolve(req);
    CHECK_MSG(out.receipt.status == RuntimeStatus::Ok,
              out.receipt.reason + " | " + out.receipt.canonical_json);
    if (out.receipt.status == RuntimeStatus::Ok) {
        check_receipt_wellformed(out.receipt);
        CHECK(out.receipt.source_kind == "explicit-metadata");
        CHECK(!out.receipt.probe_performed);
        CHECK(out.receipt.catalog_matched_builtin);
        CHECK(!out.receipt.catalog_generic_fallback);
        CHECK(out.receipt.arch_known_family);
        CHECK(out.receipt.arch_family == "lfm2");
        CHECK(out.receipt.arch_loop_supported);
        CHECK(out.receipt.arch_hop_support);
        CHECK(out.receipt.arch_kv_shared_policy == "shared");
        CHECK(out.receipt.effective_context == 4096u);
        CHECK(out.receipt.effective_loops == 4u);
        CHECK(out.receipt.admitted);
        CHECK(out.receipt.parallel_cap >= 1u && out.receipt.parallel_cap <= 4u);
        CHECK(out.receipt.kv_loop_ratio <= 1.000001);
        CHECK(out.receipt.has_hop_plan);
        CHECK(out.receipt.hop_plan.status == hop_compiler::Status::Ok);
        CHECK(out.receipt.hop_plan.hop_count == 4u);
        CHECK(out.receipt.hop_plan.core_begin == 4u);
        CHECK(out.receipt.hop_plan.core_end == 12u);
        CHECK(hop_compiler::verify_receipt(out.receipt.hop_plan));
        CHECK(registry::verify_receipt(out.receipt));

        // Nested hop plan tamper.
        ResolutionReceipt th = out.receipt;
        th.hop_plan.hop_count = 3u;
        CHECK(!registry::verify_receipt(th));

        // Determinism across fresh runtime.
        ModelRegistryRuntime fresh;
        RuntimeResult again = fresh.resolve(req);
        CHECK(again.receipt.canonical_json == out.receipt.canonical_json);
        CHECK(again.receipt.digest == out.receipt.digest);
    }

    // Loop not allowed by policy.
    {
        RuntimeRequest r = make_request(make_lfm2_meta());
        r.policy.loop_allowed = false;
        r.policy.requested_loops = 2u;
        RuntimeResult x = runtime.resolve(r);
        CHECK(x.receipt.status == RuntimeStatus::PolicyRejected);
        CHECK(x.receipt.reason == "NODATA:loop-not-allowed-by-policy");
        CHECK(!x.receipt.admitted);
        CHECK(!x.receipt.has_hop_plan);
        check_receipt_wellformed(x.receipt);
    }

    // Hop not allowed by policy.
    {
        RuntimeRequest r = make_request(make_lfm2_meta());
        r.policy.hop_allowed = false;
        r.policy.requested_hops = 2u;
        RuntimeResult x = runtime.resolve(r);
        CHECK(x.receipt.status == RuntimeStatus::PolicyRejected);
        CHECK(x.receipt.reason == "NODATA:hop-not-allowed-by-policy");
        check_receipt_wellformed(x.receipt);
    }

    // Context beyond model maximum.
    {
        RuntimeRequest r = make_request(make_lfm2_meta());
        r.policy.max_context_tokens = 128001u;
        RuntimeResult x = runtime.resolve(r);
        CHECK(x.receipt.status == RuntimeStatus::PolicyRejected);
        CHECK(x.receipt.reason == "NODATA:unsupported-context");
        check_receipt_wellformed(x.receipt);
    }
}

void test_conflicts_and_malformed_metadata() {
    std::printf("[TEST][SYNTHETIC] conflicts_malformed_and_unknown_fallback\n");
    ModelRegistryRuntime runtime;

    // Known arch metadata conflict (lfm2 built-in expects 16 layers).
    {
        catalog::RawMetadata m = make_lfm2_meta();
        m.n_layer = 15u;
        m.n_head_kv_per_layer.assign(15u, 8u);
        RuntimeRequest r = make_request(m);
        RuntimeResult x = runtime.resolve(r);
        CHECK(x.receipt.status == RuntimeStatus::CatalogRejected);
        CHECK(starts_with(x.receipt.reason, "NODATA:metadata-mismatch:"));
        CHECK(!x.receipt.catalog_resolved);
        check_receipt_wellformed(x.receipt);
    }

    // Quantization tag/file-type conflict.
    {
        catalog::RawMetadata m = make_generic_meta();
        m.file_type = 7; // Q8_0
        m.quantization = "Q4_K_M";
        RuntimeRequest r = make_request(m);
        RuntimeResult x = runtime.resolve(r);
        CHECK(x.receipt.status == RuntimeStatus::CatalogRejected);
        CHECK(x.receipt.reason == "NODATA:metadata-mismatch:quantization");
        check_receipt_wellformed(x.receipt);
    }

    // Unsupported quantization.
    {
        catalog::RawMetadata m = make_generic_meta();
        m.file_type.reset();
        m.quantization = "BOGUS_Q";
        RuntimeRequest r = make_request(m);
        RuntimeResult x = runtime.resolve(r);
        CHECK(x.receipt.status == RuntimeStatus::CatalogRejected);
        CHECK(starts_with(x.receipt.reason, "NODATA:unsupported-quantization"));
        check_receipt_wellformed(x.receipt);
    }

    // Missing architecture.
    {
        catalog::RawMetadata m = make_generic_meta();
        m.architecture.clear();
        RuntimeRequest r = make_request(m);
        RuntimeResult x = runtime.resolve(r);
        CHECK(x.receipt.status == RuntimeStatus::CatalogRejected);
        CHECK(x.receipt.reason == "NODATA:missing-architecture");
        check_receipt_wellformed(x.receipt);
    }

    // Unknown arch generic fallback via explicit metadata.
    {
        RuntimeRequest r = make_request(make_generic_meta());
        r.policy.max_context_tokens = 0u; // => model max
        RuntimeResult x = runtime.resolve(r);
        CHECK(x.receipt.status == RuntimeStatus::Ok);
        CHECK(x.receipt.catalog_generic_fallback);
        CHECK(x.receipt.arch_generic_fallback);
        CHECK(x.receipt.effective_context == 4096u);
        check_receipt_wellformed(x.receipt);
    }

    // Conflicting inputs: path + explicit metadata.
    {
        RuntimeRequest r = make_request(make_generic_meta());
        r.gguf_path = "/tmp/opencode/r142/whatever.gguf";
        RuntimeResult x = runtime.resolve(r);
        CHECK(x.receipt.status == RuntimeStatus::InvalidRequest);
        CHECK(x.receipt.reason == "RED:conflicting-input");
        check_receipt_wellformed(x.receipt);
    }

    // Empty input.
    {
        RuntimeRequest r;
        RuntimeResult x = runtime.resolve(r);
        CHECK(x.receipt.status == RuntimeStatus::InvalidRequest);
        CHECK(x.receipt.reason == "NODATA:no-model-input");
        check_receipt_wellformed(x.receipt);
    }

    // Malformed policy.
    {
        RuntimeRequest r = make_request(make_generic_meta());
        r.policy.max_slots = 9u;
        RuntimeResult x = runtime.resolve(r);
        CHECK(x.receipt.status == RuntimeStatus::InvalidRequest);
        CHECK(x.receipt.reason == "RED:invalid-policy:max-slots");
        check_receipt_wellformed(x.receipt);
    }

    // Unsupported hop request on generic fallback (no hop capability).
    {
        RuntimeRequest r = make_request(make_generic_meta());
        r.policy.hop_allowed = true;
        r.policy.requested_hops = 2u;
        RuntimeResult x = runtime.resolve(r);
        CHECK(x.receipt.status == RuntimeStatus::PolicyRejected);
        CHECK(x.receipt.reason == "NODATA:hop-unsupported-arch");
        check_receipt_wellformed(x.receipt);
    }
}

void test_resource_and_quiet_hours_fail_closed() {
    std::printf("[TEST][SYNTHETIC] resource_and_quiet_hours_fail_closed\n");
    ModelRegistryRuntime runtime;

    // Quiet hours (23:00 inside 21..09) fail closed.
    {
        RuntimeRequest r = make_request(make_generic_meta());
        r.policy.max_context_tokens = 2048u;
        r.policy.local_hour = 23u;
        r.policy.allow_quiet_hours = false;
        RuntimeResult x = runtime.resolve(r);
        CHECK(x.receipt.status == RuntimeStatus::ResourceRejected);
        CHECK(x.receipt.reason == "NODATA:local-model-forbidden-quiet-hours");
        CHECK(x.receipt.resource_planned);
        CHECK(!x.receipt.admitted);
        CHECK(x.receipt.quiet_hours);
        CHECK(!x.receipt.quiet_override_used);
        check_receipt_wellformed(x.receipt);
    }

    // Explicit quiet-hours override.
    {
        RuntimeRequest r = make_request(make_generic_meta());
        r.policy.max_context_tokens = 2048u;
        r.policy.local_hour = 23u;
        r.policy.allow_quiet_hours = true;
        RuntimeResult x = runtime.resolve(r);
        CHECK(x.receipt.status == RuntimeStatus::Ok);
        CHECK(x.receipt.quiet_hours);
        CHECK(x.receipt.quiet_override_used);
        CHECK(x.receipt.quiet_override_reason == "OK:sleep-window-override");
        CHECK(x.receipt.admitted);
        check_receipt_wellformed(x.receipt);
    }

    // Over-budget VRAM -> fail closed.
    {
        RuntimeRequest r = make_request(make_generic_meta());
        r.policy.max_context_tokens = 2048u;
        r.memory = make_memory(100ULL * kMiB, 200ULL * kMiB);
        RuntimeResult x = runtime.resolve(r);
        CHECK(x.receipt.status == RuntimeStatus::ResourceRejected);
        CHECK(x.receipt.reason == "NODATA:vram-budget-exceeded");
        CHECK(!x.receipt.admitted);
        check_receipt_wellformed(x.receipt);
    }

    // Unknown memory -> typed NODATA.
    {
        RuntimeRequest r = make_request(make_generic_meta());
        r.policy.max_context_tokens = 2048u;
        r.memory = make_memory(0u, 0u, false);
        RuntimeResult x = runtime.resolve(r);
        CHECK(x.receipt.status == RuntimeStatus::ResourceRejected);
        CHECK(x.receipt.reason == "NODATA:memory-unknown");
        check_receipt_wellformed(x.receipt);
    }

    // Max slots policy caps parallel admission.
    {
        RuntimeRequest r = make_request(make_generic_meta());
        r.policy.max_context_tokens = 1024u;
        r.policy.max_slots = 1u;
        RuntimeResult x = runtime.resolve(r);
        CHECK(x.receipt.status == RuntimeStatus::Ok);
        CHECK(x.receipt.admitted);
        CHECK(x.receipt.parallel_cap == 1u);
        check_receipt_wellformed(x.receipt);
    }
}

void test_cache_behavior_and_invalidation() {
    std::printf("[TEST][SYNTHETIC] cache_hit_stale_eviction_invalidation\n");
    RuntimeResolverOptions opts;
    opts.enable_cache = true;
    opts.max_cache_entries = 2u;
    ModelRegistryRuntime runtime(catalog::builtin_catalog(),
                                 dynarch::DynamicArchRegistry::builtin(), opts);

    RuntimeRequest req_a = make_request(make_generic_meta());
    req_a.policy.max_context_tokens = 1024u;
    req_a.policy.local_hour = 12u;
    RuntimeResult first = runtime.resolve(req_a);
    CHECK(first.receipt.status == RuntimeStatus::Ok);
    CHECK(first.cache == CacheDisposition::Miss);
    CHECK(runtime.cache_size() == 1u);
    CHECK(runtime.cache_stats().misses == 1u);

    RuntimeResult second = runtime.resolve(req_a);
    CHECK(second.receipt.status == RuntimeStatus::Ok);
    CHECK(second.cache == CacheDisposition::Hit);
    CHECK(second.receipt.canonical_json == first.receipt.canonical_json);
    CHECK(second.receipt.digest == first.receipt.digest);
    CHECK(runtime.cache_stats().hits == 1u);
    CHECK(runtime.cache_size() == 1u);

    // Same descriptor, changed policy => stale invalidation + new receipt.
    RuntimeRequest req_a_noon = req_a;
    req_a_noon.policy.local_hour = 13u;
    RuntimeResult noon = runtime.resolve(req_a_noon);
    CHECK(noon.receipt.status == RuntimeStatus::Ok);
    CHECK(noon.cache == CacheDisposition::StaleInvalidated);
    CHECK(runtime.cache_stats().stale_invalidations >= 1u);
    CHECK(noon.receipt.canonical_json != first.receipt.canonical_json);
    check_receipt_wellformed(noon.receipt);

    // Second descriptors -> fill capacity and force FIFO eviction.
    catalog::RawMetadata meta_b = make_generic_meta();
    meta_b.name = "acme-tiny-b";
    RuntimeRequest req_b = make_request(meta_b);
    req_b.policy.max_context_tokens = 1024u;
    RuntimeResult b = runtime.resolve(req_b);
    CHECK(b.receipt.status == RuntimeStatus::Ok);
    CHECK(b.cache == CacheDisposition::Miss);
    CHECK(runtime.cache_size() == 2u);

    catalog::RawMetadata meta_c = make_generic_meta();
    meta_c.name = "acme-tiny-c";
    RuntimeRequest req_c = make_request(meta_c);
    req_c.policy.max_context_tokens = 1024u;
    RuntimeResult c = runtime.resolve(req_c);
    CHECK(c.receipt.status == RuntimeStatus::Ok);
    CHECK(c.cache == CacheDisposition::Miss);
    CHECK(runtime.cache_size() == 2u);
    CHECK(runtime.cache_stats().evictions >= 1u);

    // Explicit invalidation.
    runtime.invalidate_cache();
    CHECK(runtime.cache_size() == 0u);
    CHECK(runtime.cache_stats().invalidations == 1u);
    RuntimeResult after_clear = runtime.resolve(req_a);
    CHECK(after_clear.cache == CacheDisposition::Miss);
    RuntimeResult after_clear2 = runtime.resolve(req_a);
    CHECK(after_clear2.cache == CacheDisposition::Hit);
    CHECK(after_clear2.receipt.digest == first.receipt.digest);

    // Cache disabled.
    RuntimeResolverOptions no_cache;
    no_cache.enable_cache = false;
    ModelRegistryRuntime disabled(catalog::builtin_catalog(),
                                  dynarch::DynamicArchRegistry::builtin(), no_cache);
    RuntimeResult d1 = disabled.resolve(req_a);
    RuntimeResult d2 = disabled.resolve(req_a);
    CHECK(d1.cache == CacheDisposition::Miss);
    CHECK(d2.cache == CacheDisposition::Miss);
    CHECK(disabled.cache_size() == 0u);
    CHECK(d1.receipt.digest == d2.receipt.digest);

    // Source-path file replacement purges stale entry for the same path.
    const std::string path = "/tmp/opencode/r142/r142_cache_fixture_" +
                             std::to_string(static_cast<long long>(::getpid())) +
                             ".gguf";
    CHECK(write_file(path, make_generic_gguf(8u, "acme-tiny")));
    RuntimeRequest freq = make_request(catalog::RawMetadata{});
    freq.gguf_path = path;
    freq.policy.max_context_tokens = 1024u;
    RuntimeResult f1 = runtime.resolve(freq);
    CHECK(f1.receipt.status == RuntimeStatus::Ok);
    CHECK(f1.receipt.catalog_descriptor.n_layer == 8u);

    CHECK(write_file(path, make_generic_gguf(10u, "acme-tiny")));
    const uint64_t stale_before = runtime.cache_stats().stale_invalidations;
    RuntimeResult f2 = runtime.resolve(freq);
    CHECK(f2.receipt.status == RuntimeStatus::Ok);
    CHECK(f2.receipt.catalog_descriptor.n_layer == 10u);
    CHECK(f2.receipt.digest != f1.receipt.digest);
    CHECK(runtime.cache_stats().stale_invalidations > stale_before);
    CHECK(runtime.cache_size() <= 2u);
    std::remove(path.c_str());
}

} // namespace

int main() {
    test_synthetic_gguf_pipeline();
    test_real_local_gguf_probe_optional();
    test_explicit_known_lfm2_loops_hops();
    test_conflicts_and_malformed_metadata();
    test_resource_and_quiet_hours_fail_closed();
    test_cache_behavior_and_invalidation();

    std::printf("test_model_registry_runtime: %d passed, %d failed\n",
                g_passed, g_failed);
    return g_failed == 0 ? 0 : 1;
}
