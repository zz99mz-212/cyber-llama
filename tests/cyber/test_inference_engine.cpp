// Standalone C++17 unit test for cyber_llama::inference (R274).
// Zero external test framework dependencies.
//
// SYNTHETIC FIXTURES ONLY: the vocabulary, chat messages, backend logits and
// KV rows below are hand-constructed. This is not a live model evaluation,
// not a benchmark and not evidence of production LLM quality. It checks the
// unified engine's orchestration, typed fail-closed gates, KV horizon codec,
// optional evidence / hop stages, metrics, determinism and receipts.
//
// Classical CPU integration prototype only: no quantum algorithm or speedup.

#include "cyber_llama/inference_engine.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace {

using namespace cyber_llama;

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

TestRunner g_runner;

#define CHECK(expr) g_runner.check((expr), #expr, __FILE__, __LINE__)
#define CHECK_MSG(expr, msg) g_runner.check((expr), #expr, __FILE__, __LINE__, (msg))

bool is_hex64(const std::string & value) {
    if (value.size() != 64) return false;
    for (char c : value) {
        if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'))) return false;
    }
    return true;
}

bool has_prefix(const std::string & value, const char * prefix) {
    return value.rfind(prefix, 0) == 0;
}

std::vector<token_codec::VocabEntry> make_vocab() {
    std::vector<token_codec::VocabEntry> entries;
    const char * texts[] = {"a", "b", "c", "d", "e", "f", "g", "h"};
    for (uint32_t id = 0; id < 8; ++id) {
        token_codec::VocabEntry entry;
        entry.id = id;
        entry.text = texts[id];
        entry.score = -static_cast<float>(id);
        entry.type = token_codec::TokenType::Normal;
        entries.push_back(entry);
    }
    // Complete byte fallback so the generic chat template (whose punctuation is
    // not in the toy normal vocabulary) stays tokenizable.
    for (uint32_t byte = 0; byte < 256; ++byte) {
        token_codec::VocabEntry entry;
        entry.id = 8 + byte;
        char spelling[8];
        std::snprintf(spelling, sizeof(spelling), "<0x%02X>",
                      static_cast<unsigned>(byte));
        entry.text = spelling;
        entry.type = token_codec::TokenType::Byte;
        entries.push_back(entry);
    }
    return entries;
}

model_adapter::AdapterSpec make_adapter_spec() {
    model_adapter::AdapterSpec spec;
    spec.model.model_id = "synthetic-local";
    spec.model.architecture = "synthetic";
    spec.model.name = "R274 synthetic";
    spec.model.context_length = 64;
    spec.model.n_vocab = 264;
    spec.model.n_layer = 2;
    spec.model.n_embd = 8;
    spec.model.n_head = 2;
    spec.model.n_head_kv = 1;
    spec.vocab_entries = make_vocab();
    spec.family = chat_template::Family::Generic;
    spec.auto_detect_family = true;
    spec.allow_generic_fallback = true;
    spec.context_budget_tokens = 64;
    spec.output_reserve_tokens = 8;
    return spec;
}

// Deterministic synthetic next-token logits: a pure function of (step,
// context, vocabulary size, bias). No weights are loaded.
inference::BackendFn make_backend(int bias = 0) {
    return [bias](const inference::BackendStepInput & input,
                  inference::BackendStepOutput & output) {
        if (input.n_vocab <= 0 || input.context == nullptr) return false;
        const uint32_t last =
                input.context->empty() ? 0u : input.context->back();
        output.logits.assign(static_cast<size_t>(input.n_vocab), 0.0f);
        for (int32_t id = 0; id < input.n_vocab; ++id) {
            const int mixed = (id * 7 + static_cast<int>(last) * 3 +
                               static_cast<int>(input.step) * 5 + bias) %
                              11;
            output.logits[static_cast<size_t>(id)] =
                    static_cast<float>(mixed - 5);
        }
        output.kv_row = {static_cast<float>(last),
                         static_cast<float>(input.step),
                         0.5f, -0.25f, 1.0f, 2.0f, 3.0f, 4.0f};
        output.stop = false;
        return true;
    };
}

inference::EngineConfig make_config(inference::BackendFn backend = make_backend()) {
    inference::EngineConfig config;
    config.adapter = make_adapter_spec();
    config.hooks.backend = std::move(backend);
    config.default_max_new_tokens = 4;
    config.hard_max_new_tokens = 16;
    config.kv_horizon_rows = 2;
    return config;
}

bool start_ready(inference::InferenceEngine & engine, uint64_t now_ms = 1) {
    using lifecycle::Dependency;
    using lifecycle::HealthStatus;
    bool ok = true;
    ok = engine.report_dependency(Dependency::ModelLoad, HealthStatus::Healthy,
                                  "synthetic", now_ms) == inference::Code::Ok &&
         ok;
    ok = engine.report_dependency(Dependency::KvStore, HealthStatus::Healthy,
                                  "synthetic", now_ms) == inference::Code::Ok &&
         ok;
    ok = engine.report_dependency(Dependency::GpuThermal, HealthStatus::Healthy,
                                  "synthetic", now_ms) == inference::Code::Ok &&
         ok;
    ok = engine.report_dependency(Dependency::Disk, HealthStatus::Healthy,
                                  "synthetic", now_ms) == inference::Code::Ok &&
         ok;
    ok = engine.start(now_ms) == inference::Code::Ok && ok;
    return ok;
}

inference::Request make_request() {
    inference::Request request;
    request.request_id = "req-1";
    chat_template::Message message;
    message.role = chat_template::Role::User;
    message.content = "ab";
    request.messages.push_back(message);
    request.max_new_tokens = 4;
    request.stream = true;
    return request;
}

inference::EngineConfig make_loop_config(
        inference::BackendFn backend = make_backend(),
        bool native_supported = true) {
    inference::EngineConfig config = make_config(std::move(backend));
    config.loop.native_supported = native_supported;
    config.loop.n_layer = 8; // exercise the default 25%-75% split too
    return config;
}

inference::LoopRequest loop_overrides(int mode, int n_loops) {
    inference::LoopRequest overrides;
    overrides.mode = mode;
    overrides.n_loops = n_loops;
    overrides.core_start = 0;
    overrides.core_end = 2;
    return overrides;
}

inference::Request make_loop_request(int mode, int n_loops,
                                     uint32_t max_new_tokens = 2) {
    inference::Request request = make_request();
    request.stream = false;
    request.max_new_tokens = max_new_tokens;
    request.loop = loop_overrides(mode, n_loops);
    return request;
}

struct HintLog {
    std::vector<inference::LoopStepHint> hints;
    std::vector<bool> present;
};

inference::BackendFn make_recording_backend(std::shared_ptr<HintLog> log,
                                            int bias = 0) {
    inference::BackendFn base = make_backend(bias);
    return [base, log](const inference::BackendStepInput & input,
                       inference::BackendStepOutput & output) {
        log->present.push_back(input.loop != nullptr);
        log->hints.push_back(input.loop ? *input.loop
                                       : inference::LoopStepHint{});
        return base(input, output);
    };
}

int argmax(const std::vector<float> & logits) {
    int best = -1;
    for (size_t i = 0; i < logits.size(); ++i) {
        if (!std::isfinite(logits[i])) continue;
        if (best < 0 || logits[i] > logits[static_cast<size_t>(best)]) {
            best = static_cast<int>(i);
        }
    }
    return best;
}

// ---------------------------------------------------------------------------
// Workspace fixtures: temporary rights-gated trees under the system temp dir.
// ---------------------------------------------------------------------------

namespace fs = std::filesystem;

struct FixtureTree {
    fs::path root;

    FixtureTree() {
        std::error_code ec;
        root = fs::temp_directory_path(ec) / "cyber_llama_w13_workspace_fixture";
        if (ec) root = fs::path("cyber_llama_w13_workspace_fixture");
        fs::remove_all(root, ec);
        fs::create_directories(root, ec);
    }
    ~FixtureTree() {
        std::error_code ec;
        fs::remove_all(root, ec);
    }
    FixtureTree(const FixtureTree &) = delete;
    FixtureTree & operator=(const FixtureTree &) = delete;

    fs::path write(const std::string & rel, const std::string & content) {
        const fs::path path = root / rel;
        std::error_code ec;
        fs::create_directories(path.parent_path(), ec);
        std::ofstream out(path, std::ios::binary);
        out.write(content.data(),
                  static_cast<std::streamsize>(content.size()));
        out.close();
        return path;
    }
};

distill::SourceRootSpec make_root(const std::string & id, const fs::path & path,
                                  distill::RightsBasis basis,
                                  const std::string & license,
                                  bool owner_authorized = true) {
    distill::SourceRootSpec spec;
    spec.id = id;
    spec.root = path.string();
    spec.license_id = license;
    spec.basis = basis;
    spec.owner_authorized = owner_authorized;
    return spec;
}

workspace::IndexConfig make_index_config() {
    workspace::IndexConfig config;
    config.walk.extension_allowlist = {".md", ".txt"};
    config.chunk_bytes = 64;
    config.max_chunk_bytes = 128;
    config.max_chunks = 512;
    config.dataset_id = "w13-fixture";
    return config;
}

workspace::WorkspaceIndex build_fixture_index(const FixtureTree & tree) {
    std::vector<distill::SourceRootSpec> roots;
    roots.push_back(make_root("owned", tree.root / "owned",
                              distill::RightsBasis::OperatorOwned, "MIT"));
    roots.push_back(make_root("denied", tree.root / "denied",
                              distill::RightsBasis::Proprietary,
                              "proprietary-eula"));
    const workspace::IndexBuild build =
            workspace::build_workspace_index(roots, make_index_config());
    CHECK_MSG(build.status == workspace::Status::Ok, build.reason);
    return build.index;
}

void populate_fixture(FixtureTree & tree) {
    tree.write("owned/alpha.md",
               "alpha claim supported by workspace evidence\n"
               "gamma premise supported by workspace evidence\n"
               "unrelated sentence about delta\n");
    tree.write("owned/beta.md",
               "beta claim is absent from the local workspace index\n");
    tree.write("denied/secret.md",
               "quasar proprietary marker must never be indexed\n");
}

inference::EngineConfig make_workspace_config(
        inference::BackendFn backend = make_backend()) {
    inference::EngineConfig config = make_config(std::move(backend));
    config.adapter.model.context_length = 512;
    config.adapter.context_budget_tokens = 512;
    config.default_max_new_tokens = 4;
    config.hard_max_new_tokens = 16;
    return config;
}

inference::Request make_workspace_request(const FixtureTree & tree,
                                          bool inject = true) {
    inference::Request request = make_request();
    request.stream = false;
    request.max_new_tokens = 4;
    request.enable_workspace = true;
    request.workspace.roots.push_back(
            make_root("owned", tree.root / "owned",
                      distill::RightsBasis::OperatorOwned, "MIT"));
    request.workspace.index_config = make_index_config();
    request.workspace.query = "alpha claim";
    request.workspace.max_evidence = 2;
    request.workspace.max_evidence_bytes = 512;
    request.workspace.inject_evidence_context = inject;
    request.workspace.reasoning.enabled = true;
    request.workspace.reasoning.question = "is the alpha claim supported?";
    request.workspace.reasoning.goal_claim = "alpha claim";
    return request;
}

// ---------------------------------------------------------------------------
// 1. Status tokens / scope
// ---------------------------------------------------------------------------

void test_status_tokens_and_scope() {
    CHECK(inference::code_kind(inference::Code::Ok) == inference::Kind::Ok);
    CHECK(inference::code_kind(inference::Code::NoDataCancelled) ==
          inference::Kind::NoData);
    CHECK(inference::code_kind(inference::Code::RedDecode) ==
          inference::Kind::Red);
    CHECK(std::string(inference::code_reason(inference::Code::Ok)) == "OK");
    CHECK(has_prefix(inference::code_reason(inference::Code::NoDataSleepGate),
                     "NODATA:"));
    CHECK(has_prefix(inference::code_reason(inference::Code::RedTamper),
                     "RED:"));
    CHECK(std::string(inference::execution_class()) ==
          "classical-cpu-deterministic");
    CHECK(std::string(inference::scope_note()).find("synthetic") !=
          std::string::npos);
}

// ---------------------------------------------------------------------------
// 2. Load / profile / health API
// ---------------------------------------------------------------------------

void test_load_profile_health() {
    inference::InferenceEngine engine;
    CHECK(engine.load(make_config()) == inference::Code::Ok);
    CHECK(engine.loaded());
    CHECK(engine.adapter().valid());
    CHECK(is_hex64(engine.config_sha256()));

    runtime_profiles::ResolvedProfile profile;
    CHECK(engine.profile(profile) == inference::Code::Ok);
    CHECK(is_hex64(profile.receipt_sha256));
    CHECK(profile.selected_profile == "default");

    inference::HealthView health;
    CHECK(engine.health(health, 12) == inference::Code::NoDataThermalGate);
    CHECK(!health.ready);
    CHECK(!health.thermal_ok);
    CHECK(health.dependencies.size() == lifecycle::kDependencyCount);

    CHECK(start_ready(engine));
    CHECK(engine.health(health, 12) == inference::Code::Ok);
    CHECK(health.ready);
    CHECK(health.thermal_ok);
    CHECK(health.deps_healthy);
    CHECK(health.sleep_allowed);
    CHECK(health.metrics_catalog.ok());

    // Unloaded engine is typed absence, not a fabricated profile.
    inference::InferenceEngine empty;
    runtime_profiles::ResolvedProfile none;
    CHECK(empty.profile(none) == inference::Code::NoDataMissingProfile);
    CHECK(empty.health(health, 12) == inference::Code::NoDataNotLoaded);
}

// ---------------------------------------------------------------------------
// 3. Valid streaming request: tokens + receipt + metrics
// ---------------------------------------------------------------------------

void test_valid_streaming_request() {
    inference::EngineConfig config = make_config();
    int streamed_tokens = 0;
    bool streamed_done = false;
    config.hooks.stream = [&](const inference::StreamEvent & event) {
        if (event.kind == inference::StreamEvent::Kind::Token) ++streamed_tokens;
        if (event.kind == inference::StreamEvent::Kind::Done) streamed_done = true;
        return true;
    };
    inference::InferenceEngine engine;
    CHECK(engine.load(config) == inference::Code::Ok);
    CHECK(start_ready(engine));

    inference::Request request = make_request();
    inference::Response response = engine.generate(request);
    CHECK_MSG(response.ok(), response.detail);
    CHECK(response.tokens.size() == 4);
    CHECK(!response.text.empty());
    CHECK(streamed_tokens == 4);
    CHECK(streamed_done);
    CHECK(response.events.size() == 5); // 4 tokens + done
    CHECK(response.kv.rows == 4);
    CHECK(response.kv.flushes == 2); // horizon 2
    CHECK(response.kv.policy == "f16");
    CHECK(response.kv.bits == 8);
    CHECK(response.kv.wire_bytes > 0);
    CHECK(response.kv.memory_ratio > 0.0);
    CHECK(response.kv.rel_frobenius_error >= 0.0);
    CHECK(is_hex64(response.kv.wire_sha256));

    CHECK(is_hex64(response.receipt.prompt_sha256));
    CHECK(is_hex64(response.receipt.tokens_sha256));
    CHECK(is_hex64(response.receipt.output_sha256));
    CHECK(is_hex64(response.receipt.decode_last_receipt_sha256));
    CHECK(is_hex64(response.receipt.kv_receipt_sha256));
    CHECK(is_hex64(response.receipt.receipt_sha256));
    std::string reason;
    CHECK(inference::verify_receipt(response.receipt, &reason));
    CHECK(reason == "OK");

    CHECK(response.metrics.requests == 1);
    CHECK(response.metrics.ok == 1);
    CHECK(response.metrics.tokens == 4);
    CHECK(response.metrics.kv_flushes == 2);
    CHECK(response.metrics.kv_wire_bytes == response.kv.wire_bytes);
    CHECK(response.metrics.prometheus.find(
                  "cyber_llama_engine_requests_total") != std::string::npos);
    CHECK(!response.metrics.json.empty());
}

// ---------------------------------------------------------------------------
// 4. Profile codec selection
// ---------------------------------------------------------------------------

void test_profile_codec_selection() {
    inference::InferenceEngine engine;
    CHECK(engine.load(make_config()) == inference::Code::Ok);
    CHECK(start_ready(engine));

    inference::Request request = make_request();
    request.profile_patch["inference.kv_cache_type"] =
            runtime_profiles::make_string("q4_0");
    inference::Response response = engine.generate(request);
    CHECK_MSG(response.ok(), response.detail);
    CHECK(response.kv.policy == "q4_0");
    CHECK(response.kv.bits == 4);

    inference::Request default_request = make_request();
    inference::Response default_response = engine.generate(default_request);
    CHECK_MSG(default_response.ok(), default_response.detail);
    CHECK(default_response.kv.policy == "f16");
    CHECK(default_response.kv.bits == 8);

    // Unknown keys are rejected by the profile layer (typed, fail closed).
    inference::Request bad = make_request();
    bad.profile_patch["inference.not_a_key"] =
            runtime_profiles::make_int(1);
    inference::Response bad_response = engine.generate(bad);
    CHECK(!bad_response.ok());
    CHECK(has_prefix(bad_response.reason, "NODATA:") ||
          has_prefix(bad_response.reason, "RED:"));
    CHECK(bad_response.tokens.empty());
    CHECK(bad_response.text.empty());
}

// ---------------------------------------------------------------------------
// 5. Matched controls: simple AR, no-compression
// ---------------------------------------------------------------------------

void test_matched_controls() {
    inference::EngineConfig config = make_config();
    inference::InferenceEngine engine;
    CHECK(engine.load(config) == inference::Code::Ok);
    CHECK(start_ready(engine));

    inference::Request request = make_request();
    request.stream = false;
    request.max_new_tokens = 4;
    sampling_policy::PolicyConfig greedy;
    greedy.temperature = 0.0;
    greedy.greedy = true;
    request.sampling = greedy;
    inference::Response response = engine.generate(request);
    CHECK_MSG(response.ok(), response.detail);
    CHECK(response.tokens.size() == 4);

    // Manual simple AR loop over the same synthetic backend.
    model_adapter::AdapterRenderResult render;
    std::vector<uint32_t> context;
    CHECK(engine.adapter().encode_conversation(
                  request.messages, request.tools, context, render) ==
          model_adapter::AdapterCode::Ok);
    std::vector<uint32_t> manual;
    for (uint32_t step = 0; step < 4; ++step) {
        inference::BackendStepInput input;
        input.step = step;
        input.context = &context;
        input.n_vocab = static_cast<int32_t>(engine.adapter().vocabulary().size());
        inference::BackendStepOutput output;
        CHECK(config.hooks.backend(input, output));
        const int token = argmax(output.logits);
        CHECK(token >= 0);
        manual.push_back(static_cast<uint32_t>(token));
        context.push_back(static_cast<uint32_t>(token));
    }
    CHECK(manual == response.tokens);

    // KV compression is an observability/limits control: disabling it must not
    // change the sampled token sequence (the backend never sees KV bytes).
    inference::Request no_kv = request;
    no_kv.enable_kv = false;
    inference::Response no_kv_response = engine.generate(no_kv);
    CHECK_MSG(no_kv_response.ok(), no_kv_response.detail);
    CHECK(no_kv_response.tokens == response.tokens);
    CHECK(no_kv_response.kv.policy == "disabled");
    CHECK(no_kv_response.kv.flushes == 0);
    CHECK(no_kv_response.kv.wire_bytes == 0);
}

// ---------------------------------------------------------------------------
// 6. Determinism and receipt tamper
// ---------------------------------------------------------------------------

void test_determinism_and_tamper() {
    inference::InferenceEngine engine;
    CHECK(engine.load(make_config()) == inference::Code::Ok);
    CHECK(start_ready(engine));

    inference::Request request = make_request();
    inference::Response first = engine.generate(request);
    inference::Response second = engine.generate(request);
    CHECK(first.ok());
    CHECK(second.ok());
    CHECK(first.tokens == second.tokens);
    CHECK(first.text == second.text);
    CHECK(first.receipt.receipt_sha256 == second.receipt.receipt_sha256);
    CHECK(first.kv.wire_sha256 == second.kv.wire_sha256);

    std::string reason;
    CHECK(inference::verify_receipt(first.receipt, &reason));
    inference::Receipt tampered = first.receipt;
    tampered.output_sha256 = std::string(64, '0');
    CHECK(!inference::verify_receipt(tampered, &reason));
    CHECK(reason == "RED:tamper");

    inference::Receipt canonical_tamper = first.receipt;
    canonical_tamper.canonical_json.push_back(' ');
    CHECK(!inference::verify_receipt(canonical_tamper, &reason));

    inference::Receipt digest_tamper = first.receipt;
    digest_tamper.receipt_sha256 = std::string(64, 'f');
    CHECK(!inference::verify_receipt(digest_tamper, &reason));
}

// ---------------------------------------------------------------------------
// 7. Fail-closed gates
// ---------------------------------------------------------------------------

void test_fail_closed_gates() {
    uint64_t now = 10;
    inference::InferenceEngine engine;
    CHECK(engine.load(make_config()) == inference::Code::Ok);
    CHECK(start_ready(engine, now));

    // Sleep (quiet hours) gate: default window is 21..9, fail closed.
    inference::Request sleep = make_request();
    sleep.local_hour = 22;
    inference::Response sleep_response = engine.generate(sleep);
    CHECK(sleep_response.code == inference::Code::NoDataSleepGate);
    CHECK(has_prefix(sleep_response.reason, "NODATA:"));
    CHECK(sleep_response.tokens.empty());
    CHECK(sleep_response.text.empty());

    // Thermal gate: GpuThermal failing after Ready.
    CHECK(engine.report_dependency(lifecycle::Dependency::GpuThermal,
                                   lifecycle::HealthStatus::Failing,
                                   "synthetic-overheat", now) ==
          inference::Code::Ok);
    inference::Request thermal = make_request();
    inference::Response thermal_response = engine.generate(thermal);
    CHECK(thermal_response.code == inference::Code::NoDataThermalGate);
    CHECK(thermal_response.tokens.empty());
    CHECK(engine.report_dependency(lifecycle::Dependency::GpuThermal,
                                   lifecycle::HealthStatus::Healthy,
                                   "synthetic-cooled", now) ==
          inference::Code::Ok);

    // Explicit cancellation.
    inference::Request cancelled = make_request();
    cancelled.cancel = true;
    inference::Response cancelled_response = engine.generate(cancelled);
    CHECK(cancelled_response.code == inference::Code::NoDataCancelled);
    CHECK(cancelled_response.tokens.empty());

    // Stream consumer cancellation after the first token.
    inference::EngineConfig stream_config = make_config();
    stream_config.hooks.stream = [](const inference::StreamEvent & event) {
        return event.kind != inference::StreamEvent::Kind::Token;
    };
    inference::InferenceEngine stream_engine;
    CHECK(stream_engine.load(stream_config) == inference::Code::Ok);
    CHECK(start_ready(stream_engine, now));
    inference::Response stream_response =
            stream_engine.generate(make_request());
    CHECK(stream_response.code == inference::Code::NoDataCancelled);
    CHECK(stream_response.tokens.empty());
    CHECK(stream_response.text.empty());

    // Missing backend.
    inference::EngineConfig no_backend = make_config();
    no_backend.hooks.backend = inference::BackendFn();
    inference::InferenceEngine no_backend_engine;
    CHECK(no_backend_engine.load(no_backend) == inference::Code::Ok);
    CHECK(start_ready(no_backend_engine, now));
    inference::Response no_backend_response =
            no_backend_engine.generate(make_request());
    CHECK(no_backend_response.code == inference::Code::NoDataMissingBackend);

    // Missing verifier / rejecting verifier.
    inference::Request verify = make_request();
    verify.require_verifier = true;
    inference::Response no_verifier = engine.generate(verify);
    CHECK(no_verifier.code == inference::Code::NoDataMissingVerifier);

    inference::EngineConfig reject_config = make_config();
    reject_config.hooks.verifier = [](const std::string &, std::string & detail) {
        detail = "synthetic-verifier-rejected";
        return inference::VerifyVerdict::Rejected;
    };
    inference::InferenceEngine reject_engine;
    CHECK(reject_engine.load(reject_config) == inference::Code::Ok);
    CHECK(start_ready(reject_engine, now));
    inference::Response rejected = reject_engine.generate(verify);
    CHECK(rejected.code == inference::Code::RedVerifierRejected);
    CHECK(rejected.tokens.empty());
    CHECK(rejected.text.empty());

    // Grammar mask that cannot be satisfied fails closed with a typed code.
    inference::Request grammar = make_request();
    grammar.grammar_schema =
            grammar_guard::Schema::enumeration({"zz-not-in-vocab"});
    inference::Response grammar_response = engine.generate(grammar);
    CHECK(!grammar_response.ok());
    CHECK(has_prefix(grammar_response.reason, "NODATA:") ||
          has_prefix(grammar_response.reason, "RED:"));
    CHECK(grammar_response.tokens.empty());
}

// ---------------------------------------------------------------------------
// 8. Optional knowledge router and multi-hop stages
// ---------------------------------------------------------------------------

knowledge::AdapterSpec evidence_adapter(bool conflicting) {
    knowledge::AdapterSpec spec;
    spec.kind = knowledge::AdapterKind::Local;
    spec.name = "synthetic-evidence";
    spec.fn = [conflicting](const knowledge::AdapterRequest &) {
        knowledge::AdapterResult result;
        knowledge::EvidenceCandidate first;
        first.id = "e1";
        first.source_uri = "kg://synthetic/doc1";
        first.title = "synthetic";
        first.text = "four";
        first.claim_key = "answer";
        first.claim_value = "four";
        first.source = knowledge::SourceKind::WorkspaceKG;
        first.rights = knowledge::Rights::Permissive;
        first.confidence = 0.9;
        first.content_sha256 = knowledge::sha256_hex(first.text);
        result.candidates.push_back(first);
        if (conflicting) {
            knowledge::EvidenceCandidate second = first;
            second.id = "e2";
            second.source_uri = "kg://synthetic/doc2";
            second.text = "five";
            second.claim_value = "five";
            second.content_sha256 = knowledge::sha256_hex(second.text);
            result.candidates.push_back(second);
        }
        return result;
    };
    return spec;
}

void test_optional_stages() {
    uint64_t now = 100;
    inference::EngineConfig config = make_config();
    multi_hop::MultiHopConfig hop_config;
    multi_hop::HopSchedule schedule;
    multi_hop::LayerWindow window;
    window.first_layer = 0;
    window.last_layer_exclusive = 2;
    window.gated_kv = true;
    schedule.hops.push_back({window});
    hop_config.schedule = schedule;
    hop_config.kv_budget.base_kv_bytes = 100;
    hop_config.kv_budget.gated_kv_bytes = 10;
    hop_config.halt.min_hops = 1;
    hop_config.halt.max_hops = 1;
    config.hooks.hop_executor =
            [](const multi_hop::LatentWorkspace & input,
               const std::vector<multi_hop::LayerWindow> &,
               int32_t,
               multi_hop::LatentWorkspace & output,
               double * contraction) -> multi_hop::Status {
        output.data.resize(input.data.size());
        for (size_t i = 0; i < input.data.size(); ++i) {
            output.data[i] = input.data[i] * 0.5;
        }
        if (contraction) *contraction = 0.5;
        return multi_hop::Status::Ok;
    };
    inference::InferenceEngine engine;
    CHECK(engine.load(config) == inference::Code::Ok);
    CHECK(start_ready(engine, now));

    // Missing adapters for the knowledge stage.
    inference::Request missing_evidence = make_request();
    missing_evidence.enable_knowledge = true;
    CHECK(engine.generate(missing_evidence).code ==
          inference::Code::NoDataMissingEvidenceAdapter);

    // Adapter yields nothing -> typed NODATA, no fabricated answer.
    inference::Request empty_evidence = make_request();
    empty_evidence.enable_knowledge = true;
    empty_evidence.question = "synthetic question";
    knowledge::AdapterSpec empty_adapter;
    empty_adapter.kind = knowledge::AdapterKind::Local;
    empty_adapter.name = "empty";
    empty_adapter.fn = [](const knowledge::AdapterRequest &) {
        return knowledge::AdapterResult{};
    };
    empty_evidence.evidence_adapters.push_back(empty_adapter);
    inference::Response empty_response = engine.generate(empty_evidence);
    CHECK(empty_response.code == inference::Code::NoDataNoEvidence);
    CHECK(empty_response.tokens.empty());

    // Conflicting evidence -> typed RED.
    inference::Request conflict = make_request();
    conflict.enable_knowledge = true;
    conflict.question = "synthetic question";
    conflict.evidence_adapters.push_back(evidence_adapter(true));
    CHECK(engine.generate(conflict).code == inference::Code::RedEvidence);

    // Grounded evidence -> a FACT answer appears beside the generated text.
    inference::Request grounded = make_request();
    grounded.enable_knowledge = true;
    grounded.question = "synthetic question";
    grounded.evidence_adapters.push_back(evidence_adapter(false));
    inference::Response grounded_response = engine.generate(grounded);
    CHECK_MSG(grounded_response.ok(), grounded_response.detail);
    CHECK(grounded_response.evidence_class ==
          knowledge::EpistemicClass::Fact);
    CHECK(grounded_response.evidence_answer.find("FACT") != std::string::npos);
    CHECK(grounded_response.citations.size() == 1);
    CHECK(is_hex64(grounded_response.receipt.evidence_digest));
    CHECK(grounded_response.metrics.evidence_routes >= 1);

    // Missing hop executor.
    inference::Request missing_hop = make_request();
    missing_hop.enable_multi_hop = true;
    inference::InferenceEngine no_hop;
    CHECK(no_hop.load(make_config()) == inference::Code::Ok);
    CHECK(start_ready(no_hop, now));
    CHECK(no_hop.generate(missing_hop).code ==
          inference::Code::NoDataMissingHopExecutor);

    // Successful hop run.
    inference::Request good_hop = make_request();
    good_hop.enable_multi_hop = true;
    good_hop.hop_config = hop_config;
    good_hop.hop_input.data = {1.0, 0.0, -2.0};
    inference::Response hop_response = engine.generate(good_hop);
    CHECK_MSG(hop_response.ok(), hop_response.detail);
    CHECK(hop_response.hop.status == multi_hop::Status::Ok);
    CHECK(is_hex64(hop_response.hop.receipt_sha256));
    CHECK(is_hex64(hop_response.receipt.hop_receipt_sha256));

    // Executor failure -> typed NODATA.
    inference::EngineConfig failing = config;
    failing.hooks.hop_executor =
            [](const multi_hop::LatentWorkspace &,
               const std::vector<multi_hop::LayerWindow> &,
               int32_t,
               multi_hop::LatentWorkspace &,
               double *) -> multi_hop::Status {
        return multi_hop::Status::ExecutorFailure;
    };
    inference::InferenceEngine failing_engine;
    CHECK(failing_engine.load(failing) == inference::Code::Ok);
    CHECK(start_ready(failing_engine, now));
    inference::Request bad_hop = good_hop;
    inference::Response bad_hop_response = failing_engine.generate(bad_hop);
    CHECK(bad_hop_response.code == inference::Code::NoDataHopRejected);
}

// ---------------------------------------------------------------------------
// 9. Metrics catalog and exposition
// ---------------------------------------------------------------------------

void test_metrics_registry() {
    inference::InferenceEngine engine;
    CHECK(engine.load(make_config()) == inference::Code::Ok);
    CHECK(start_ready(engine));
    inference::Request request = make_request();
    request.stream = false;
    CHECK(engine.generate(request).ok());

    const inference::MetricsView view = engine.metrics();
    CHECK(view.reason == "OBSERVED");
    CHECK(view.requests == 1);
    CHECK(view.ok == 1);
    CHECK(view.tokens == 4);
    CHECK(view.prometheus.find("cyber_llama_engine_tokens_total") !=
          std::string::npos);
    CHECK(view.prometheus.find("cyber_llama_engine_kv_flushes_total") !=
          std::string::npos);
    CHECK(!view.json.empty());

    inference::HealthView health;
    CHECK(engine.health(health, 12) == inference::Code::Ok);
    CHECK(health.metrics_catalog.ok());
}

// ---------------------------------------------------------------------------
// 10. Loop configuration precedence (profile -> request patch -> typed request)
// ---------------------------------------------------------------------------

void test_loop_config_precedence() {
    inference::EngineConfig config = make_loop_config();
    runtime_profiles::Document document;
    document.settings["loop.enabled"] = runtime_profiles::make_bool(true);
    document.settings["loop.mode"] = runtime_profiles::make_string("heun");
    document.settings["loop.n_loops"] = runtime_profiles::make_int(3);
    document.settings["loop.core_start"] = runtime_profiles::make_int(0);
    document.settings["loop.core_end"] = runtime_profiles::make_int(2);
    document.settings["loop.alpha_0"] = runtime_profiles::make_double(0.2);
    document.settings["loop.decay_gamma"] = runtime_profiles::make_double(0.5);
    document.settings["loop.norm_match"] = runtime_profiles::make_bool(false);
    config.profile_document = document;

    inference::InferenceEngine engine;
    CHECK(engine.load(config) == inference::Code::Ok);
    CHECK(start_ready(engine));

    inference::Request from_profile = make_request();
    from_profile.stream = false;
    from_profile.max_new_tokens = 2;
    inference::Response profile_response = engine.generate(from_profile);
    CHECK_MSG(profile_response.ok(), profile_response.detail);
    CHECK(profile_response.loop.configured);
    CHECK(profile_response.loop.active);
    CHECK(profile_response.loop.mode == "heun_rk2_midpoint");
    CHECK(profile_response.loop.mode_value == 2);
    CHECK(profile_response.loop.n_loops == 3);
    CHECK(std::fabs(profile_response.loop.alpha_0 - 0.2f) < 1.0e-6f);
    CHECK(std::fabs(profile_response.loop.decay_gamma - 0.5f) < 1.0e-6f);
    CHECK(!profile_response.loop.norm_match);
    CHECK(profile_response.loop.core_start == 0);
    CHECK(profile_response.loop.core_end == 2);
    CHECK(profile_response.receipt.loop_mode == "heun_rk2_midpoint");
    CHECK(profile_response.receipt.loop_n_loops == 3);

    // request_patch outranks the profile document; the typed request outranks
    // both.
    inference::Request layered = from_profile;
    layered.profile_patch["loop.mode"] = runtime_profiles::make_string("rk4");
    layered.profile_patch["loop.n_loops"] = runtime_profiles::make_int(4);
    layered.profile_patch["loop.alpha_0"] =
            runtime_profiles::make_double(0.3);
    layered.loop = loop_overrides(1, 2);
    layered.loop->alpha_0 = 0.6f;
    layered.loop->norm_match = true;
    layered.loop->hybrid_attn_only = false;
    inference::Response layered_response = engine.generate(layered);
    CHECK_MSG(layered_response.ok(), layered_response.detail);
    CHECK(layered_response.loop.mode == "anchored_banach_core");
    CHECK(layered_response.loop.mode_value == 1);
    CHECK(layered_response.loop.n_loops == 2);
    CHECK(std::fabs(layered_response.loop.alpha_0 - 0.6f) < 1.0e-6f);
    CHECK(std::fabs(layered_response.loop.decay_gamma - 0.5f) < 1.0e-6f);
    CHECK(layered_response.loop.norm_match);
    CHECK(!layered_response.loop.hybrid_attn_only);

    // Alias normalization is owned by runtime_profiles: "rk4" -> mode 4.
    inference::Request alias = from_profile;
    alias.profile_patch["loop.mode"] = runtime_profiles::make_string("rk4");
    inference::Response alias_response = engine.generate(alias);
    CHECK_MSG(alias_response.ok(), alias_response.detail);
    CHECK(alias_response.loop.mode == "rk4_residual");
    CHECK(alias_response.loop.mode_value == 4);
}

// ---------------------------------------------------------------------------
// 11. Matched controls for modes 0-4 and eval counts
// ---------------------------------------------------------------------------

void test_loop_matched_controls_and_eval_counts() {
    auto log = std::make_shared<HintLog>();
    inference::EngineConfig config =
            make_loop_config(make_recording_backend(log));
    inference::InferenceEngine engine;
    CHECK(engine.load(config) == inference::Code::Ok);
    CHECK(start_ready(engine));

    inference::Request off = make_request();
    off.stream = false;
    off.max_new_tokens = 2;
    inference::Response off_response = engine.generate(off);
    CHECK_MSG(off_response.ok(), off_response.detail);
    CHECK(!off_response.loop.active);
    CHECK(off_response.loop.mode == "off");
    CHECK(off_response.loop.core_evaluations == 0);
    CHECK(off_response.receipt.loop_mode == "off");
    CHECK(off_response.receipt.loop_n_loops == 0);
    CHECK(off_response.receipt.loop_core_evaluations == 0);
    CHECK(off_response.receipt.loop_receipt_sha256 == "none");
    CHECK(log->present.size() == 2);
    CHECK(!log->present[0]);
    CHECK(!log->present[1]);

    // A typed mode 0 with n_loops 2 is still the ordinary control.
    log->hints.clear();
    log->present.clear();
    inference::Response mode_zero = engine.generate(make_loop_request(0, 2));
    CHECK_MSG(mode_zero.ok(), mode_zero.detail);
    CHECK(!mode_zero.loop.active);
    CHECK(mode_zero.tokens == off_response.tokens);
    CHECK(mode_zero.receipt.loop_mode == "off");
    CHECK(log->present.size() == 2);
    CHECK(!log->present[0]);

    struct Expect {
        int mode;
        uint64_t per_token;
        const char * name;
    };
    const Expect expects[] = {
            {1, 2, "anchored_banach_core"},
            {2, 4, "heun_rk2_midpoint"},
            {3, 2, "accelerated_fixed_point"},
            {4, 8, "rk4_residual"},
    };
    for (const Expect & expect : expects) {
        log->hints.clear();
        log->present.clear();
        inference::Request request = make_loop_request(expect.mode, 2);
        inference::Response response = engine.generate(request);
        CHECK_MSG(response.ok(), response.detail);
        CHECK(response.tokens == off_response.tokens); // matched control
        CHECK(response.loop.active);
        CHECK(response.loop.mode == expect.name);
        CHECK(response.loop.n_loops == 2);
        CHECK(response.loop.max_token_evaluations == expect.per_token);
        CHECK(response.loop.core_evaluations == expect.per_token * 2);
        CHECK(response.loop.depth_tokens == 2);
        CHECK(response.loop.max_depth_used == 2);
        CHECK(response.receipt.loop_mode == expect.name);
        CHECK(response.receipt.loop_n_loops == 2);
        CHECK(response.receipt.loop_core_evaluations == expect.per_token * 2);
        CHECK(is_hex64(response.receipt.loop_receipt_sha256));
        CHECK(response.metrics.loop_runs >= 1);
        CHECK(response.metrics.loop_core_evaluations >= expect.per_token * 2);
        CHECK(response.metrics.prometheus.find(
                      "cyber_llama_engine_loop_core_evaluations_total") !=
              std::string::npos);
        CHECK(log->present.size() == 2);
        for (size_t index = 0; index < log->hints.size(); ++index) {
            CHECK(log->present[index]);
            CHECK(log->hints[index].active);
            CHECK(log->hints[index].mode == expect.mode);
            CHECK(log->hints[index].n_loops == 2);
            CHECK(log->hints[index].core_evaluations == expect.per_token);
            CHECK(log->hints[index].configured_loops == 2);
        }
        std::string reason;
        CHECK(inference::verify_receipt(response.receipt, &reason));
    }

    // Mode 5 (ADAPTIVE_TRUST_REGION, v2 loop lane) is a valid mode: one core
    // evaluation per pass, so 2 passes over 2 depth tokens give 4 core evals.
    // The committing evaluation of the final pass is the loop output.
    log->hints.clear();
    log->present.clear();
    inference::Response mode_five = engine.generate(make_loop_request(5, 2));
    CHECK_MSG(mode_five.ok(), mode_five.detail);
    CHECK(mode_five.loop.active);
    CHECK(mode_five.loop.mode == "adaptive_trust_region");
    CHECK(mode_five.loop.mode_value == 5);
    CHECK(mode_five.loop.n_loops == 2);
    CHECK(mode_five.loop.max_token_evaluations == 2);
    CHECK(mode_five.loop.core_evaluations == 4);
    CHECK(mode_five.loop.depth_tokens == 2);
    CHECK(mode_five.loop.max_depth_used == 2);
    CHECK(mode_five.receipt.loop_mode == "adaptive_trust_region");
    CHECK(mode_five.receipt.loop_n_loops == 2);
    CHECK(mode_five.receipt.loop_core_evaluations == 4);
    CHECK(is_hex64(mode_five.receipt.loop_receipt_sha256));
    CHECK(mode_five.metrics.loop_runs >= 1);
    CHECK(mode_five.metrics.loop_core_evaluations >= 4);
    CHECK(log->present.size() == 2);
    for (size_t index = 0; index < log->hints.size(); ++index) {
        CHECK(log->present[index]);
        CHECK(log->hints[index].active);
        CHECK(log->hints[index].mode == 5);
        CHECK(log->hints[index].n_loops == 2);
        CHECK(log->hints[index].core_evaluations == 2);
    }
    std::string mode_five_reason;
    CHECK(inference::verify_receipt(mode_five.receipt, &mode_five_reason));
    CHECK(mode_five_reason == "OK");
}

// ---------------------------------------------------------------------------
// 11b. Mode 5 profile alias / env config telemetry
// ---------------------------------------------------------------------------

void test_loop_mode5_profile_alias_env() {
    auto log = std::make_shared<HintLog>();
    inference::EngineConfig config =
            make_loop_config(make_recording_backend(log));
    runtime_profiles::Document document;
    document.settings["loop.enabled"] = runtime_profiles::make_bool(true);
    document.settings["loop.mode"] =
            runtime_profiles::make_string("trust-region");
    document.settings["loop.n_loops"] = runtime_profiles::make_int(2);
    document.settings["loop.core_start"] = runtime_profiles::make_int(0);
    document.settings["loop.core_end"] = runtime_profiles::make_int(2);
    config.profile_document = document;

    inference::InferenceEngine engine;
    CHECK(engine.load(config) == inference::Code::Ok);
    CHECK(start_ready(engine));

    inference::Request request = make_request();
    request.stream = false;
    request.max_new_tokens = 2;
    inference::Response response = engine.generate(request);
    CHECK_MSG(response.ok(), response.detail);
    CHECK(response.loop.active);
    CHECK(response.loop.mode == "adaptive_trust_region");
    CHECK(response.loop.mode_value == 5);
    CHECK(response.loop.n_loops == 2);
    CHECK(response.loop.max_token_evaluations == 2);
    CHECK(response.loop.core_evaluations == 4);
    CHECK(response.loop.depth_tokens == 2);
    CHECK(response.receipt.loop_mode == "adaptive_trust_region");
    CHECK(response.receipt.loop_n_loops == 2);
    CHECK(response.receipt.loop_core_evaluations == 4);
    CHECK(is_hex64(response.receipt.loop_receipt_sha256));
    CHECK(response.metrics.loop_runs >= 1);
    CHECK(response.metrics.loop_core_evaluations >= 4);
    std::string reason;
    CHECK(inference::verify_receipt(response.receipt, &reason));
    CHECK(reason == "OK");
    CHECK(log->present.size() == 2);
    for (size_t index = 0; index < log->hints.size(); ++index) {
        CHECK(log->present[index]);
        CHECK(log->hints[index].active);
        CHECK(log->hints[index].mode == 5);
        CHECK(log->hints[index].core_evaluations == 2);
    }

    // Env override: CYBER_LLAMA_PROFILE_LOOP_MODE accepts the numeric alias.
    inference::EngineConfig env_config =
            make_loop_config(make_recording_backend(log));
    env_config.profile_document = document;
    env_config.profile_inputs.env["CYBER_LLAMA_PROFILE_LOOP_MODE"] = "5";
    inference::InferenceEngine env_engine;
    CHECK(env_engine.load(env_config) == inference::Code::Ok);
    CHECK(start_ready(env_engine));
    inference::Response env_response = env_engine.generate(request);
    CHECK_MSG(env_response.ok(), env_response.detail);
    CHECK(env_response.loop.mode == "adaptive_trust_region");
    CHECK(env_response.loop.mode_value == 5);
    CHECK(env_response.receipt.loop_mode == "adaptive_trust_region");
    CHECK(env_response.receipt.loop_core_evaluations == 4);

    // Explicit typed request mode 5 outranks the profile alias.
    inference::Request typed = request;
    typed.loop = loop_overrides(5, 2);
    inference::Response typed_response = engine.generate(typed);
    CHECK_MSG(typed_response.ok(), typed_response.detail);
    CHECK(typed_response.loop.mode == "adaptive_trust_region");
    CHECK(typed_response.loop.mode_value == 5);
    CHECK(typed_response.receipt.loop_mode == "adaptive_trust_region");
}

// ---------------------------------------------------------------------------
// 12. Invalid loop configuration fails closed
// ---------------------------------------------------------------------------

void test_loop_invalid_config_fails_closed() {
    auto log = std::make_shared<HintLog>();
    inference::EngineConfig config =
            make_loop_config(make_recording_backend(log));
    inference::InferenceEngine engine;
    CHECK(engine.load(config) == inference::Code::Ok);
    CHECK(start_ready(engine));

    const auto expect_red = [&engine](const inference::Request & request) {
        inference::Response response = engine.generate(request);
        CHECK(!response.ok());
        CHECK(response.code == inference::Code::RedLoopConfig);
        CHECK(has_prefix(response.reason, "RED:"));
        CHECK(response.tokens.empty());
        CHECK(response.text.empty());
    };

    expect_red(make_loop_request(6, 2)); // invalid mode (valid range is 0..5)
    expect_red(make_loop_request(1, 0)); // n_loops below bound
    expect_red(make_loop_request(1, 9)); // n_loops above bound

    {
        inference::Request request = make_loop_request(1, 2);
        request.loop->alpha_0 = 0.0f;
        expect_red(request);
    }
    {
        inference::Request request = make_loop_request(1, 2);
        request.loop->decay_gamma = 1.5f;
        expect_red(request);
    }
    {
        inference::Request request = make_loop_request(1, 2);
        request.loop->core_end = -1; // mixed explicit/default
        expect_red(request);
    }
    {
        inference::Request request = make_loop_request(1, 2);
        request.loop->core_start = 2;
        request.loop->core_end = 2; // empty range
        expect_red(request);
    }
    {
        inference::Request request = make_loop_request(1, 2);
        request.loop->max_kv_ratio = 1.5;
        expect_red(request);
    }
    {
        inference::Request request = make_loop_request(1, 2);
        request.loop->min_loops = 3;
        request.loop->max_loops = 2;
        expect_red(request);
    }
    {
        inference::Request request = make_loop_request(1, 2);
        request.loop->enabled = false;
        expect_red(request);
    }

    // A non-OFF mode on a non-loop architecture is typed absence, not a pass.
    inference::EngineConfig no_native =
            make_loop_config(make_backend(), false);
    inference::InferenceEngine no_native_engine;
    CHECK(no_native_engine.load(no_native) == inference::Code::Ok);
    CHECK(start_ready(no_native_engine));
    inference::Response unsupported =
            no_native_engine.generate(make_loop_request(1, 2));
    CHECK(unsupported.code == inference::Code::NoDataLoopUnsupported);
    CHECK(unsupported.reason == "NODATA:loop-unsupported");
    CHECK(unsupported.tokens.empty());
    CHECK(unsupported.text.empty());

    // OFF remains valid on the same architecture.
    inference::Request off = make_request();
    off.stream = false;
    off.max_new_tokens = 1;
    CHECK(no_native_engine.generate(off).ok());

    // Every failure above happened before any backend step.
    CHECK(log->present.empty());
}

// ---------------------------------------------------------------------------
// 13. Simulated loop executor hook
// ---------------------------------------------------------------------------

void test_loop_executor_hook() {
    struct ExecLog {
        std::vector<inference::LoopExecutionInput> inputs;
    };
    auto log = std::make_shared<ExecLog>();
    inference::EngineConfig config = make_loop_config();
    config.hooks.loop_executor =
            [log](const inference::LoopExecutionInput & input,
                  inference::LoopExecutionOutput & output) {
                log->inputs.push_back(input);
                output.accepted = true;
                output.n_loops = input.config.n_loops;
                output.core_evaluations = cyber_llama::loop::
                        total_core_evaluations(static_cast<int32_t>(
                                                       input.config.mode),
                                               input.config.n_loops);
                output.receipt_sha256 = std::string(64, 'a');
                return true;
            };
    inference::InferenceEngine engine;
    CHECK(engine.load(config) == inference::Code::Ok);
    CHECK(start_ready(engine));

    inference::Request request = make_loop_request(2, 2, 3);
    inference::Response first = engine.generate(request);
    CHECK_MSG(first.ok(), first.detail);
    CHECK(log->inputs.size() == 3);
    int32_t commit_steps = 0;
    for (const inference::LoopExecutionInput & input : log->inputs) {
        CHECK(input.config.mode ==
              cyber_llama::loop::LoopMode::HEUN_RK2_MIDPOINT);
        CHECK(input.config.n_loops == 2);
        CHECK(input.config.core_start == 0);
        CHECK(input.config.core_end == 2);
        CHECK(input.commit_plan.size() == 4);
        for (const loop::LoopCommitStep & step : input.commit_plan) {
            if (step.commit_state) ++commit_steps;
        }
    }
    CHECK(commit_steps == 3); // exactly one committing stage per token
    CHECK(log->inputs[1].history_length ==
          log->inputs[0].history_length + 1);

    inference::Response second = engine.generate(request);
    CHECK_MSG(second.ok(), second.detail);
    CHECK(second.loop.receipt_sha256 == first.loop.receipt_sha256);

    inference::Response mode4 = engine.generate(make_loop_request(4, 2, 3));
    CHECK_MSG(mode4.ok(), mode4.detail);
    CHECK(mode4.loop.receipt_sha256 != first.loop.receipt_sha256);

    // Rejecting executor -> typed NODATA, no output.
    inference::EngineConfig rejecting = make_loop_config();
    rejecting.hooks.loop_executor =
            [](const inference::LoopExecutionInput &,
               inference::LoopExecutionOutput & output) {
                output.accepted = false;
                return true;
            };
    inference::InferenceEngine rejecting_engine;
    CHECK(rejecting_engine.load(rejecting) == inference::Code::Ok);
    CHECK(start_ready(rejecting_engine));
    inference::Response rejected =
            rejecting_engine.generate(make_loop_request(1, 2, 2));
    CHECK(rejected.code == inference::Code::NoDataLoopRejected);
    CHECK(rejected.tokens.empty());
    CHECK(rejected.text.empty());

    // Callback failure -> typed NODATA.
    inference::EngineConfig failing = make_loop_config();
    failing.hooks.loop_executor =
            [](const inference::LoopExecutionInput &,
               inference::LoopExecutionOutput &) { return false; };
    inference::InferenceEngine failing_engine;
    CHECK(failing_engine.load(failing) == inference::Code::Ok);
    CHECK(start_ready(failing_engine));
    CHECK(failing_engine.generate(make_loop_request(1, 2, 2)).code ==
          inference::Code::NoDataLoopRejected);

    // Out-of-window depth -> RED.
    inference::EngineConfig over_depth = make_loop_config();
    over_depth.hooks.loop_executor =
            [](const inference::LoopExecutionInput &,
               inference::LoopExecutionOutput & output) {
                output.n_loops = 9;
                return true;
            };
    inference::InferenceEngine over_depth_engine;
    CHECK(over_depth_engine.load(over_depth) == inference::Code::Ok);
    CHECK(start_ready(over_depth_engine));
    CHECK(over_depth_engine.generate(make_loop_request(1, 2, 2)).code ==
          inference::Code::RedLoopConfig);

    // Inflated eval count -> RED.
    inference::EngineConfig inflated = make_loop_config();
    inflated.hooks.loop_executor =
            [](const inference::LoopExecutionInput &,
               inference::LoopExecutionOutput & output) {
                output.n_loops = 2;
                output.core_evaluations = 999;
                return true;
            };
    inference::InferenceEngine inflated_engine;
    CHECK(inflated_engine.load(inflated) == inference::Code::Ok);
    CHECK(start_ready(inflated_engine));
    CHECK(inflated_engine.generate(make_loop_request(1, 2, 2)).code ==
          inference::Code::RedLoopConfig);
}

// ---------------------------------------------------------------------------
// 14. Adaptive per-token depth
// ---------------------------------------------------------------------------

void test_loop_adaptive_depth() {
    auto log = std::make_shared<HintLog>();
    inference::EngineConfig config =
            make_loop_config(make_recording_backend(log));
    inference::InferenceEngine engine;
    CHECK(engine.load(config) == inference::Code::Ok);
    CHECK(start_ready(engine));

    inference::Request request = make_loop_request(1, 4, 6);
    request.loop->adaptive_depth = true;
    request.loop->min_loops = 1;
    request.loop->max_loops = 4;
    inference::Response response = engine.generate(request);
    CHECK_MSG(response.ok(), response.detail);
    CHECK(response.loop.adaptive_depth);
    CHECK(log->hints.size() == 6);
    CHECK(log->hints[0].n_loops == 1); // no previous evidence -> floor
    uint64_t hinted = 0;
    for (const inference::LoopStepHint & hint : log->hints) {
        hinted += hint.core_evaluations;
        CHECK(hint.n_loops >= 1);
        CHECK(hint.n_loops <= 4);
    }
    CHECK(hinted == response.loop.core_evaluations);
    CHECK(response.loop.max_depth_used >= 2); // flat synthetic logits escalate
    CHECK(response.loop.max_depth_used <= 4);
}

// ---------------------------------------------------------------------------
// 15. Deterministic loop receipt, tamper and default-off identity
// ---------------------------------------------------------------------------

void test_loop_receipt_determinism_and_tamper() {
    inference::EngineConfig config = make_loop_config();
    inference::InferenceEngine engine;
    CHECK(engine.load(config) == inference::Code::Ok);
    CHECK(start_ready(engine));

    inference::Request request = make_loop_request(4, 2, 3);
    inference::Response first = engine.generate(request);
    inference::Response second = engine.generate(request);
    CHECK_MSG(first.ok(), first.detail);
    CHECK_MSG(second.ok(), second.detail);
    CHECK(first.tokens == second.tokens);
    CHECK(first.text == second.text);
    CHECK(first.loop.receipt_sha256 == second.loop.receipt_sha256);
    CHECK(first.receipt.receipt_sha256 == second.receipt.receipt_sha256);

    std::string reason;
    CHECK(inference::verify_receipt(first.receipt, &reason));
    CHECK(reason == "OK");

    inference::Receipt loop_receipt_tamper = first.receipt;
    loop_receipt_tamper.loop_receipt_sha256 = std::string(64, '0');
    CHECK(!inference::verify_receipt(loop_receipt_tamper, &reason));
    CHECK(reason == "RED:tamper");

    inference::Receipt loop_evals_tamper = first.receipt;
    loop_evals_tamper.loop_core_evaluations += 1;
    CHECK(!inference::verify_receipt(loop_evals_tamper, &reason));

    // Default OFF and an explicitly empty loop override resolve identically.
    inference::Request plain = make_request();
    plain.stream = false;
    plain.max_new_tokens = 2;
    inference::Request explicit_off = plain;
    explicit_off.loop = inference::LoopRequest{};
    inference::Response plain_response = engine.generate(plain);
    inference::Response off_response = engine.generate(explicit_off);
    CHECK_MSG(plain_response.ok(), plain_response.detail);
    CHECK_MSG(off_response.ok(), off_response.detail);
    CHECK(plain_response.tokens == off_response.tokens);
    CHECK(plain_response.text == off_response.text);
    CHECK(plain_response.receipt.receipt_sha256 ==
          off_response.receipt.receipt_sha256);
    CHECK(!off_response.loop.active);
    CHECK(off_response.loop.mode == "off");
    CHECK(off_response.receipt.loop_mode == "off");
    CHECK(off_response.receipt.loop_n_loops == 0);
    CHECK(off_response.receipt.loop_receipt_sha256 == "none");
}

// ---------------------------------------------------------------------------
// 16. Loop KV budget telemetry
// ---------------------------------------------------------------------------

void test_loop_kv_budget() {
    inference::EngineConfig config = make_loop_config();
    inference::InferenceEngine engine;
    CHECK(engine.load(config) == inference::Code::Ok);
    CHECK(start_ready(engine));

    inference::Request shared = make_loop_request(2, 2, 2);
    inference::Response shared_response = engine.generate(shared);
    CHECK_MSG(shared_response.ok(), shared_response.detail);
    CHECK(shared_response.loop.kv_within_budget);
    CHECK(shared_response.loop.kv_ratio <=
          shared_response.loop.kv_max_ratio);

    inference::Request unshared = shared;
    unshared.loop->kv_shared = false;
    inference::Response unshared_response = engine.generate(unshared);
    CHECK(unshared_response.code == inference::Code::RedLoopKvBudget);
    CHECK(has_prefix(unshared_response.reason, "RED:"));
    CHECK(unshared_response.tokens.empty());
    CHECK(unshared_response.text.empty());

    // No KV rows -> zero base bytes -> nothing to exceed.
    inference::Request no_kv = unshared;
    no_kv.enable_kv = false;
    inference::Response no_kv_response = engine.generate(no_kv);
    CHECK_MSG(no_kv_response.ok(), no_kv_response.detail);
    CHECK(no_kv_response.loop.kv_ratio == 1.0);
}

// ---------------------------------------------------------------------------
// 17. Sleep / thermal / cancel gates are preserved with a loop configured
// ---------------------------------------------------------------------------

void test_loop_gates_preserved() {
    const uint64_t now = 200;
    inference::EngineConfig config = make_loop_config();
    inference::InferenceEngine engine;
    CHECK(engine.load(config) == inference::Code::Ok);
    CHECK(start_ready(engine, now));

    inference::Request sleep = make_loop_request(1, 2, 1);
    sleep.local_hour = 22;
    CHECK(engine.generate(sleep).code == inference::Code::NoDataSleepGate);

    inference::Request cancelled = make_loop_request(1, 2, 1);
    cancelled.cancel = true;
    CHECK(engine.generate(cancelled).code ==
          inference::Code::NoDataCancelled);

    CHECK(engine.report_dependency(lifecycle::Dependency::GpuThermal,
                                   lifecycle::HealthStatus::Failing,
                                   "synthetic-overheat", now) ==
          inference::Code::Ok);
    inference::Response thermal =
            engine.generate(make_loop_request(1, 2, 1));
    CHECK(thermal.code == inference::Code::NoDataThermalGate);
    CHECK(thermal.tokens.empty());
    CHECK(thermal.text.empty());
}

// ---------------------------------------------------------------------------
// 18. Workspace knowledge + native reasoning wiring
// ---------------------------------------------------------------------------

void test_workspace_status_and_scope() {
    CHECK(workspace::status_is_ok(workspace::Status::Ok));
    CHECK(workspace::status_is_nodata(workspace::Status::NoDataNoRights));
    CHECK(!workspace::status_is_nodata(workspace::Status::RedRights));
    CHECK(workspace::status_is_red(workspace::Status::RedRights));
    CHECK(std::string(workspace::status_reason(
                  workspace::Status::NoDataWebDisabled)) ==
          "NODATA:web-disabled");
    CHECK(std::string(workspace::status_reason(
                  workspace::Status::RedHook)) == "RED:hook-veto");
    CHECK(std::string(workspace::execution_class()) ==
          "classical-cpu-deterministic");
    CHECK(std::string(workspace::scope_note()).find("no accuracy claim") !=
          std::string::npos);
    CHECK(is_hex64(workspace::sha256_hex("workspace")));
}

void test_workspace_transfer_ledger() {
    FixtureTree tree;
    tree.write("owned/ledger.md", "ledger fixture\n");

    workspace::TransferLedgerRef ledger;
    CHECK(!workspace::ledger_ref_complete(ledger));

    distill::SourceRootSpec spec = make_root(
            "small-language", tree.root / "owned",
            distill::RightsBasis::OwnerAuthorized, "LicenseRef-Owner", false);
    CHECK(!workspace::authorize_from_ledger(spec, ledger));
    CHECK(!spec.owner_authorized);
    CHECK(workspace::classify_source(spec).reason ==
          "NODATA:owner-authorization-required");

    ledger.source_repo = "small_language";
    ledger.source_commit = "deadbeef";
    ledger.source_path = "src/settle/settle.cpp";
    ledger.source_sha256 = std::string(64, 'a');
    ledger.clearance_sha256 = std::string(64, 'b');
    ledger.operator_id = "operator";
    ledger.reviewer_plane = "reviewer";
    CHECK(workspace::ledger_ref_complete(ledger));
    CHECK(is_hex64(workspace::ledger_ref_digest(ledger)));
    CHECK(workspace::authorize_from_ledger(spec, ledger));
    CHECK(spec.owner_authorized);
    CHECK(workspace::classify_source(spec).exportable);

    // Proprietary material stays denied even with a complete ledger.
    distill::SourceRootSpec proprietary = make_root(
            "quasar", tree.root / "owned",
            distill::RightsBasis::Proprietary, "proprietary-eula", false);
    CHECK(!workspace::authorize_from_ledger(proprietary, ledger));
    CHECK(!proprietary.owner_authorized);
    CHECK(!workspace::classify_source(proprietary).exportable);
}

void test_workspace_index_and_retrieval() {
    FixtureTree tree;
    populate_fixture(tree);
    const workspace::WorkspaceIndex index = build_fixture_index(tree);

    CHECK(index.sources_total == 2);
    CHECK(index.sources_accepted == 1);
    CHECK(index.sources_denied == 1);
    CHECK(index.files_indexed == 2);
    CHECK(index.chunks_indexed > 0);
    CHECK(index.dataset_verified);
    CHECK(is_hex64(index.manifest_sha256));
    CHECK(is_hex64(index.index_sha256));
    CHECK(workspace::verify_index_digest(index));

    bool denied_seen = false;
    for (const workspace::IndexedSource & source : index.sources) {
        if (source.id != "denied") continue;
        denied_seen = true;
        CHECK(!source.exportable);
        CHECK(source.reason.rfind("NODATA:", 0) == 0);
    }
    CHECK(denied_seen);

    for (const workspace::EvidenceChunk & chunk : index.chunks) {
        CHECK(chunk.source_id == "owned");
        CHECK(chunk.text.find("quasar proprietary marker") == std::string::npos);
        CHECK(chunk.content_sha256 == knowledge::sha256_hex(chunk.text));
        CHECK(chunk.span_end > chunk.span_begin);
    }

    workspace::Query query;
    query.text = "alpha claim";
    query.max_results = 2;
    query.max_bytes = 256;
    const workspace::RetrievalResult retrieved =
            workspace::retrieve(index, query);
    CHECK(retrieved.status == workspace::Status::Ok);
    CHECK(!retrieved.evidence.empty());
    CHECK(is_hex64(retrieved.digest));
    for (const workspace::RetrievedEvidence & evidence : retrieved.evidence) {
        CHECK(evidence.citation.rfind("workspace://owned/", 0) == 0);
        CHECK(evidence.score > 0);
    }

    workspace::Query none;
    none.text = "zzzznomatch";
    const workspace::RetrievalResult empty = workspace::retrieve(index, none);
    CHECK(empty.status == workspace::Status::NoDataNoEvidence);
    CHECK(empty.evidence.empty());

    // Knowledge adapter: the router validates content hash and rights.
    knowledge::AdapterRequest adapter_request;
    adapter_request.query = knowledge::normalize_query("alpha claim");
    adapter_request.max_results = 2;
    const knowledge::AdapterResult adapted =
            workspace::make_knowledge_adapter(index, query).fn(adapter_request);
    CHECK(!adapted.candidates.empty());
    for (const knowledge::EvidenceCandidate & candidate :
         adapted.candidates) {
        CHECK(candidate.content_sha256 ==
              knowledge::sha256_hex(candidate.text));
        CHECK(candidate.rights == knowledge::Rights::Permissive);
        CHECK(candidate.source == knowledge::SourceKind::WorkspaceKG);
        CHECK(candidate.source_uri.rfind("workspace://owned/", 0) == 0);
    }

    // Index identity is tamper-evident.
    workspace::WorkspaceIndex tampered = index;
    CHECK(!tampered.chunks.empty());
    tampered.chunks.front().text += "x";
    CHECK(!workspace::verify_index_digest(tampered));
}

void test_workspace_web_seam() {
    workspace::WebPolicy policy;
    const auto search = [](const workspace::WebRequest & request) {
        workspace::WebOutcome outcome;
        outcome.ok = true;
        outcome.results.push_back({"https://example.org/page",
                                   "example title",
                                   request.query + " snippet"});
        return outcome;
    };
    CHECK(workspace::run_web_search(search, policy, "q").status ==
          workspace::Status::NoDataWebDisabled);

    policy.enabled = true;
    CHECK(workspace::run_web_search(workspace::WebSearchFn(), policy, "q")
                  .status == workspace::Status::NoDataWebUnavailable);
    CHECK(workspace::run_web_search(search, policy, "q").status ==
          workspace::Status::NoDataWebHostDenied);

    policy.egress.allowed_hosts = {"example.org"};
    const workspace::WebSeamResult ok =
            workspace::run_web_search(search, policy, "q");
    CHECK(ok.status == workspace::Status::Ok);
    CHECK(ok.accepted.size() == 1);
    CHECK(ok.accepted.front().url == "https://example.org/page");
    CHECK(is_hex64(ok.digest));

    const auto bad_host = [](const workspace::WebRequest &) {
        workspace::WebOutcome outcome;
        outcome.ok = true;
        outcome.results.push_back({"https://evil.example.net/x", "t", "s"});
        return outcome;
    };
    const workspace::WebSeamResult denied =
            workspace::run_web_search(bad_host, policy, "q");
    CHECK(denied.status == workspace::Status::RedWebResult);
    CHECK(denied.accepted.empty());
    CHECK(!denied.rejected.empty());

    const auto http_only = [](const workspace::WebRequest &) {
        workspace::WebOutcome outcome;
        outcome.ok = true;
        outcome.results.push_back({"http://example.org/x", "t", "s"});
        return outcome;
    };
    CHECK(workspace::run_web_search(http_only, policy, "q").status ==
          workspace::Status::RedWebResult);

    const auto oversized = [](const workspace::WebRequest &) {
        workspace::WebOutcome outcome;
        outcome.ok = true;
        outcome.results.push_back(
                {"https://example.org/x", "t", std::string(600, 'x')});
        return outcome;
    };
    CHECK(workspace::run_web_search(oversized, policy, "q").status ==
          workspace::Status::RedWebResult);

    const auto nothing = [](const workspace::WebRequest &) {
        return workspace::WebOutcome{};
    };
    CHECK(workspace::run_web_search(nothing, policy, "q").status ==
          workspace::Status::NoDataWebNoResults);
}

void test_workspace_route_and_modes() {
    workspace::ReasoningRequest request;
    request.enabled = true;
    CHECK(workspace::route_reasoning(request).mode ==
          reasoner::ReasoningMode::Deduction);

    request.route_policy = workspace::RoutePolicy::Explicit;
    request.explicit_mode = reasoner::ReasoningMode::Temporal;
    CHECK(workspace::route_reasoning(request).mode ==
          reasoner::ReasoningMode::Temporal);
    const workspace::ReasoningOutcome missing =
            workspace::run_native_reasoning(request, nullptr,
                                           workspace::ReasoningHooks());
    CHECK(missing.status == workspace::Status::NoDataModeInputMissing);
    CHECK(missing.answer_text.empty());

    request.route_policy = workspace::RoutePolicy::Auto;

    reason_modes::AbductionProblem abduction;
    reason_modes::AbductionObservation observation;
    observation.atom = "sidewalk_wet";
    observation.provenance = {"fixture", "kb#wet", "d1"};
    abduction.observations.push_back(observation);
    reason_modes::Abducible abducible;
    abducible.atom = "rained";
    abducible.prior_ppm = 900000;
    abducible.provenance = {"fixture", "kb#rain", "d2"};
    abduction.abducibles.push_back(abducible);
    reason_modes::AbductionRule rule;
    rule.id = "r1";
    rule.premises = {"rained"};
    rule.conclusion = "sidewalk_wet";
    rule.provenance = {"fixture", "kb#r1", "d3"};
    abduction.rules.push_back(rule);
    request.abduction = abduction;
    request.abduction_config.max_assumptions = 2;
    request.abduction_config.max_explanations = 8;
    request.abduction_config.require_unique_best = true;
    CHECK(workspace::route_reasoning(request).mode ==
          reasoner::ReasoningMode::Abduction);

    reason_modes::TemporalClaim claim;
    claim.id = "c1";
    claim.literal.atom = "link_up";
    claim.valid_from = 0;
    claim.valid_to = 10;
    claim.provenance = {"fixture", "kb#link", "d4"};
    request.temporal.claims.push_back(claim);
    request.temporal_config.query_ticks = {1, 5};
    const workspace::ReasoningRoute route =
            workspace::route_reasoning(request);
    CHECK(route.mode == reasoner::ReasoningMode::Temporal);
    CHECK(route.reason == "auto:temporal-inputs");

    const workspace::ReasoningOutcome temporal =
            workspace::run_native_reasoning(request, nullptr,
                                           workspace::ReasoningHooks());
    CHECK_MSG(temporal.status == workspace::Status::Ok, temporal.reason);
    CHECK(temporal.accepted);
    CHECK(temporal.answer_class == "temporal-evaluated");
    CHECK(!temporal.citations.empty());
    CHECK(temporal.control != "none");
    CHECK(workspace::verify_reasoning_outcome(temporal));

    request.temporal = reason_modes::TemporalProblem{};
    request.temporal_config.query_ticks.clear();
    const workspace::ReasoningOutcome abduced =
            workspace::run_native_reasoning(request, nullptr,
                                           workspace::ReasoningHooks());
    CHECK_MSG(abduced.status == workspace::Status::Ok, abduced.reason);
    CHECK(abduced.accepted);
    CHECK(abduced.answer_class == "hypothesis-verified");
    CHECK(workspace::verify_reasoning_outcome(abduced));

    workspace::ReasoningOutcome tampered = abduced;
    tampered.citations.push_back("workspace://forged#sha256=dead;span=0-1");
    CHECK(!workspace::verify_reasoning_outcome(tampered));
}

void test_workspace_native_reasoning_deduction() {
    FixtureTree tree;
    populate_fixture(tree);
    const workspace::WorkspaceIndex index = build_fixture_index(tree);

    workspace::ReasoningRequest request;
    request.enabled = true;
    request.question = "is the alpha claim supported?";
    request.goal_claim = "alpha claim";

    const workspace::ReasoningOutcome outcome =
            workspace::run_native_reasoning(request, &index,
                                           workspace::ReasoningHooks());
    CHECK_MSG(outcome.status == workspace::Status::Ok, outcome.reason);
    CHECK(outcome.accepted);
    CHECK(outcome.engine_verified);
    CHECK(outcome.answer_class == "verified");
    CHECK(!outcome.citations.empty());
    CHECK(outcome.evidence_requests >= 1);
    CHECK(outcome.receipt_sha256.size() == 64);
    CHECK(workspace::verify_reasoning_outcome(outcome));

    const workspace::ReasoningOutcome no_index =
            workspace::run_native_reasoning(request, nullptr,
                                           workspace::ReasoningHooks());
    CHECK(!no_index.accepted);
    CHECK(no_index.answer_text.empty());

    workspace::ReasoningRequest unsupported = request;
    unsupported.goal_claim = "epsilon unsupported claim";
    const workspace::ReasoningOutcome missing =
            workspace::run_native_reasoning(unsupported, &index,
                                           workspace::ReasoningHooks());
    CHECK(!missing.accepted);
    CHECK(missing.answer_text.empty());
    CHECK(workspace::status_is_nodata(missing.status));

    workspace::ReasoningHooks veto;
    veto.evidence = [](const workspace::EvidenceChunk &,
                       std::string & why) {
        why = "NODATA:evidence-policy";
        return false;
    };
    const workspace::ReasoningOutcome vetoed =
            workspace::run_native_reasoning(request, &index, veto);
    CHECK(!vetoed.accepted);

    workspace::ReasoningHooks cite_veto;
    cite_veto.citation = [](const std::vector<std::string> &,
                            std::string & why) {
        why = "RED:citation-policy";
        return false;
    };
    const workspace::ReasoningOutcome cited =
            workspace::run_native_reasoning(request, &index, cite_veto);
    CHECK(!cited.accepted);
    CHECK(cited.status == workspace::Status::RedHook);

    // Multi-hop rule chain: the goal has no direct evidence; the premise does,
    // and the goal is derived by firing the rule.
    workspace::ReasoningRequest chained = request;
    chained.goal_claim = "gamma conclusion";
    reasoner::InferenceRule inference_rule;
    inference_rule.id = "r-gamma";
    inference_rule.premises = {"gamma premise"};
    inference_rule.conclusion = "gamma conclusion";
    inference_rule.source = "fixture-kb";
    inference_rule.anchor = "kb#gamma-rule";
    chained.rules = {inference_rule};
    const workspace::ReasoningOutcome chained_outcome =
            workspace::run_native_reasoning(chained, &index,
                                           workspace::ReasoningHooks());
    CHECK_MSG(chained_outcome.status == workspace::Status::Ok,
              chained_outcome.reason);
    CHECK(chained_outcome.result.metrics.rules_fired == 1);
    bool rule_step = false;
    for (const std::string & step :
         chained_outcome.result.answer.proof_steps) {
        if (step.find("rule r-gamma") != std::string::npos) rule_step = true;
    }
    CHECK(rule_step);

    const workspace::ReasoningOutcome again =
            workspace::run_native_reasoning(request, &index,
                                           workspace::ReasoningHooks());
    CHECK(again.outcome_sha256 == outcome.outcome_sha256);
}

void test_workspace_engine_integration() {
    FixtureTree tree;
    populate_fixture(tree);

    inference::EngineConfig config = make_workspace_config();
    config.hooks.workspace_hooks.web_search =
            [](const workspace::WebRequest & request) {
                workspace::WebOutcome outcome;
                outcome.ok = true;
                outcome.results.push_back(
                        {"https://example.org/doc", request.query,
                         request.query + " confirmed by web evidence"});
                return outcome;
            };
    inference::InferenceEngine engine;
    CHECK(engine.load(config) == inference::Code::Ok);
    CHECK(start_ready(engine));

    // 1. Workspace evidence + native deduction verifies the answer claim.
    inference::Request request = make_workspace_request(tree);
    inference::Response response = engine.generate(request);
    CHECK_MSG(response.ok(), response.detail);
    CHECK(response.workspace.enabled);
    CHECK(response.workspace.index_ready);
    CHECK(response.workspace.verified);
    CHECK(response.workspace.grounded);
    CHECK(response.workspace.route == "deduction");
    CHECK(response.workspace.reasoning_mode == "deduction");
    CHECK(!response.workspace.citations.empty());
    CHECK(response.workspace.sources_accepted == 1);
    CHECK(response.workspace.sources_denied == 0);
    CHECK(response.workspace.evidence_injected >= 1);
    CHECK(is_hex64(response.workspace.index_sha256));
    CHECK(is_hex64(response.workspace.view_sha256));
    CHECK(response.receipt.workspace_index_sha256 ==
          response.workspace.index_sha256);
    CHECK(response.receipt.workspace_route == "deduction");
    CHECK(is_hex64(response.receipt.workspace_reasoning_receipt_sha256));
    CHECK(response.receipt.workspace_view_sha256 ==
          response.workspace.view_sha256);
    std::string receipt_reason;
    CHECK(inference::verify_receipt(response.receipt, &receipt_reason));
    CHECK(receipt_reason == "OK");

    // 2. Matched plain-AR control: same backend and request without the
    // workspace stage. This is a wiring contrast, not an accuracy claim.
    inference::Request control = request;
    control.enable_workspace = false;
    inference::Response control_response = engine.generate(control);
    CHECK_MSG(control_response.ok(), control_response.detail);
    CHECK(!control_response.workspace.enabled);
    CHECK(control_response.citations.empty());
    CHECK(!control_response.workspace.verified);
    CHECK(control_response.receipt.workspace_index_sha256 == "none");

    // 3. Multi-hop rule chain through the engine.
    inference::Request chained = make_workspace_request(tree);
    chained.workspace.query = "gamma premise";
    chained.workspace.reasoning.goal_claim = "gamma conclusion";
    reasoner::InferenceRule inference_rule;
    inference_rule.id = "r-gamma";
    inference_rule.premises = {"gamma premise"};
    inference_rule.conclusion = "gamma conclusion";
    inference_rule.source = "fixture-kb";
    inference_rule.anchor = "kb#gamma-rule";
    chained.workspace.reasoning.rules = {inference_rule};
    inference::Response chained_response = engine.generate(chained);
    CHECK_MSG(chained_response.ok(), chained_response.detail);
    CHECK(chained_response.workspace.verified);
    CHECK(chained_response.workspace.rules_fired == 1);
    CHECK(chained_response.workspace.proof_steps >= 1);

    // 4. Web evidence seam: no local evidence for the goal, the allowlisted
    // provider supplies the supporting span.
    inference::Request web = make_workspace_request(tree);
    web.workspace.query = "alpha claim";
    web.workspace.reasoning.question = "is the epsilon claim supported?";
    web.workspace.reasoning.goal_claim = "epsilon webonly claim";
    web.workspace.reasoning.allow_web = true;
    web.workspace.web_enabled = true;
    web.workspace.web_query = "epsilon webonly claim";
    web.workspace.web_policy.enabled = true;
    web.workspace.web_policy.egress.allowed_hosts = {"example.org"};
    inference::Response web_response = engine.generate(web);
    CHECK_MSG(web_response.ok(), web_response.detail);
    CHECK(web_response.workspace.web_requests == 1);
    CHECK(web_response.workspace.web_digest != "none");
    CHECK(web_response.workspace.verified);

    // 5. Empty allowlist is default-deny.
    inference::Request denied = web;
    denied.workspace.web_policy.egress.allowed_hosts.clear();
    inference::Response denied_response = engine.generate(denied);
    CHECK(denied_response.code == inference::Code::NoDataWebDenied);
    CHECK(denied_response.tokens.empty());

    // 6. Citation hook veto -> RED, typed workspace view retained.
    inference::EngineConfig veto_config = config;
    veto_config.hooks.workspace_hooks.citation =
            [](const std::vector<std::string> &, std::string & why) {
                why = "RED:citation-policy";
                return false;
            };
    inference::InferenceEngine veto_engine;
    CHECK(veto_engine.load(veto_config) == inference::Code::Ok);
    CHECK(start_ready(veto_engine));
    inference::Response veto_response = veto_engine.generate(request);
    CHECK(veto_response.code == inference::Code::RedWorkspaceHook);
    CHECK(veto_response.workspace.enabled);
    CHECK(!veto_response.workspace.verified);

    // 7. Workspace index feeding the existing knowledge router stage.
    const workspace::WorkspaceIndex index = build_fixture_index(tree);
    workspace::Query query;
    query.text = "alpha claim";
    query.max_results = 2;
    query.max_bytes = 256;
    inference::Request knowledge_request = make_request();
    knowledge_request.stream = false;
    knowledge_request.enable_knowledge = true;
    knowledge_request.question = "alpha claim";
    knowledge_request.evidence_adapters.push_back(
            workspace::make_knowledge_adapter(index, query));
    inference::Response knowledge_response =
            engine.generate(knowledge_request);
    CHECK_MSG(knowledge_response.ok(), knowledge_response.detail);
    CHECK(knowledge_response.evidence_class ==
          knowledge::EpistemicClass::Fact);
    CHECK(!knowledge_response.citations.empty());
}

// ---------------------------------------------------------------------------
// Full-weight multi-hop stage engine integration (Plan 48/49 wiring).
// ---------------------------------------------------------------------------

int32_t engine_stage_verifier(const double *, int32_t, double, double * score,
                              void *) {
    *score = 0.9;
    return 0;
}

hop_compiler::ModelDescriptor stage_hop_descriptor() {
    hop_compiler::ModelDescriptor d;
    d.name = "synthetic-engine-stage";
    d.family = hop_compiler::ArchFamily::Dense;
    d.family_tag = "dense";
    d.n_layer = 8;
    d.n_embd = 32;
    d.context_budget = 1024;
    d.shared_kv_capable = true;
    d.gated_kv_capable = true;
    d.state_commit_hook = hop_compiler::StateCommitHook::FinalPassOnly;
    d.loopable_windows = {{2u, 6u}};
    return d;
}

hop_compiler::CompileRequest stage_hop_request() {
    hop_compiler::CompileRequest r;
    r.target_hops = 2;
    r.min_hops = 1;
    r.max_hops = 2;
    r.required_context_tokens = 64;
    r.base_kv_bytes = 1000;
    r.gated_kv_bytes_per_hop = 125;
    r.fallback_to_single_hop = true;
    return r;
}

fwlc::Request stage_controller_request() {
    fwlc::Request r;
    r.task_id = "engine-stage-controller";
    r.model.name = "synthetic-engine-4x4";
    r.model.n_layers = 4;
    r.model.dim = 4;
    for (uint32_t l = 0; l < 4; ++l) {
        fwlc::LayerSpec layer;
        layer.layer = l;
        layer.shard_id = "shard-" + std::to_string(l);
        layer.shard_bytes = 1024;
        layer.shard_available = true;
        layer.self_weight = 0.72;
        layer.neighbor_weight = 0.22;
        layer.bias = 0.35;
        r.model.layers.push_back(layer);
    }
    fwlc::HopSpec hop0;
    hop0.hop_index = 0;
    hop0.layers = {0, 1};
    hop0.kv_base_bytes = 1000;
    hop0.kv_extra_bytes = 100;
    hop0.kv_shadow_raw_bytes_per_pass = 200;
    fwlc::HopSpec hop1 = hop0;
    hop1.hop_index = 1;
    hop1.layers = {2, 3};
    r.hops = {hop0, hop1};
    r.initial_state = {0.3, -0.5, 0.2, 0.4};
    return r;
}

fwlc::Config stage_controller_config() {
    fwlc::Config c = fwlc::default_config();
    c.vram_budget_bytes = 8192;
    c.max_layer_evals = 256;
    c.halt.min_loop_passes = 2;
    c.halt.max_loop_passes = 2;
    c.halt.allow_early_halt = false;
    c.kv.enabled = true;
    c.kv.compression_ratio = 0.25;
    c.kv.max_ratio = 1.25;
    c.producer_id = "engine-producer";
    c.verifier_id = "engine-independent-verifier";
    return c;
}

inference::Request make_full_weight_request() {
    inference::Request request = make_request();
    request.stream = false;
    request.max_new_tokens = 2;
    request.enable_full_weight = true;
    fwmh::StageRequest & stage = request.full_weight;
    stage.compile_hops = true;
    stage.require_hop_plan = true;
    stage.hop_descriptor = stage_hop_descriptor();
    stage.hop_compile = stage_hop_request();
    stage.controller = stage_controller_request();
    stage.controller_config = stage_controller_config();
    stage.run_controls = true;
    stage.require_controller_verifier = true;
    stage.require_final_pass_commit = true;
    stage.producer_plane = "inference_engine";
    stage.judge_plane = "fwmh_independent_verifier";
    return request;
}

void test_full_weight_engine_integration() {
    inference::EngineConfig config = make_config();
    config.hooks.full_weight_hooks.controller_verifier =
            engine_stage_verifier;

    inference::InferenceEngine engine;
    CHECK(engine.load(config) == inference::Code::Ok);
    CHECK(start_ready(engine));

    // 0. Default OFF: the existing path is unchanged and no full-weight work
    // is claimed in the view or receipt.
    inference::Request plain = make_request();
    plain.stream = false;
    inference::Response plain_response = engine.generate(plain);
    CHECK_MSG(plain_response.ok(), plain_response.detail);
    CHECK(!plain_response.full_weight.enabled);
    CHECK(plain_response.receipt.full_weight_stage_sha256 == "none");
    CHECK(plain_response.receipt.full_weight_status == "NODATA:disabled");
    CHECK(plain_response.receipt.full_weight_commit == "none");

    // 1. Enabled: the stage seals and every sub-receipt is bound into the
    // response view and the engine receipt.
    const inference::Request request = make_full_weight_request();
    inference::Response response = engine.generate(request);
    CHECK_MSG(response.ok(), response.detail);
    CHECK(response.full_weight.enabled);
    CHECK(is_hex64(response.full_weight.stage_digest));
    CHECK(is_hex64(response.full_weight.hop_plan_digest));
    CHECK(is_hex64(response.full_weight.controller_receipt_sha256));
    CHECK(response.full_weight.control_verdict != "none");
    CHECK(response.full_weight.final_pass_commit);
    CHECK(response.full_weight.commit_pass + 1 ==
          response.full_weight.passes_executed);
    CHECK(response.full_weight.verifier_independent);
    CHECK(response.receipt.full_weight_stage_sha256 ==
          response.full_weight.stage_digest);
    CHECK(response.receipt.full_weight_controller_sha256 ==
          response.full_weight.controller_receipt_sha256);
    CHECK(response.receipt.full_weight_hop_plan_sha256 ==
          response.full_weight.hop_plan_digest);
    CHECK(response.receipt.full_weight_control_verdict ==
          response.full_weight.control_verdict);
    CHECK(has_prefix(response.receipt.full_weight_commit, "final:pass="));
    std::string receipt_reason;
    CHECK(inference::verify_receipt(response.receipt, &receipt_reason));
    CHECK(receipt_reason == "OK");

    // 2. Determinism: identical request -> identical sealed stage digest.
    inference::Response again = engine.generate(request);
    CHECK_MSG(again.ok(), again.detail);
    CHECK(again.receipt.full_weight_stage_sha256 ==
          response.receipt.full_weight_stage_sha256);
    CHECK(again.receipt.receipt_sha256 != "none");

    // 3. The controller's sealed final state reaches the backend as a latent
    // carry (production seam), and stays absent when the stage is off.
    auto seen_state_size = std::make_shared<uint32_t>(0);
    inference::EngineConfig recording = config;
    inference::BackendFn base = make_backend();
    recording.hooks.backend =
            [base, seen_state_size](const inference::BackendStepInput & input,
                                    inference::BackendStepOutput & output) {
                if (input.full_weight_state != nullptr) {
                    *seen_state_size = static_cast<uint32_t>(
                            input.full_weight_state->size());
                }
                return base(input, output);
            };
    inference::InferenceEngine recording_engine;
    CHECK(recording_engine.load(recording) == inference::Code::Ok);
    CHECK(start_ready(recording_engine));
    inference::Response recorded = recording_engine.generate(request);
    CHECK_MSG(recorded.ok(), recorded.detail);
    CHECK(*seen_state_size == 4u);

    // 4. Fail closed: missing independent verifier is typed NODATA and no
    // tokens are emitted.
    inference::EngineConfig no_verifier = make_config();
    inference::InferenceEngine no_verifier_engine;
    CHECK(no_verifier_engine.load(no_verifier) == inference::Code::Ok);
    CHECK(start_ready(no_verifier_engine));
    inference::Response missing_verifier =
            no_verifier_engine.generate(make_full_weight_request());
    CHECK(missing_verifier.code == inference::Code::NoDataMissingVerifier);
    CHECK(missing_verifier.tokens.empty());
    CHECK(has_prefix(missing_verifier.reason, "NODATA:"));

    // 5. Missing weight shard -> typed NODATA mapped from the controller.
    inference::Request missing_weights = make_full_weight_request();
    missing_weights.full_weight.controller.model.layers[1].shard_available =
            false;
    inference::Response weights_response = engine.generate(missing_weights);
    CHECK(weights_response.code == inference::Code::NoDataFullWeightPlan);
    CHECK(weights_response.detail == "NODATA:missing-weights");
    CHECK(weights_response.tokens.empty());

    // 6. Unsafe intermediate commit -> RED before any decode.
    inference::Request unsafe = make_full_weight_request();
    unsafe.full_weight.controller_config.allow_intermediate_commit = true;
    inference::Response unsafe_response = engine.generate(unsafe);
    CHECK(unsafe_response.code == inference::Code::RedFullWeightConfig);
    CHECK(unsafe_response.detail == "RED:unsafe-commit");
    CHECK(unsafe_response.tokens.empty());

    // 7. Invalid hop descriptor -> RED from the hop compiler.
    inference::Request bad_hop = make_full_weight_request();
    bad_hop.full_weight.hop_descriptor.n_layer = 0;
    inference::Response bad_hop_response = engine.generate(bad_hop);
    CHECK(bad_hop_response.code == inference::Code::RedFullWeightConfig);
    CHECK(has_prefix(bad_hop_response.detail, "RED:"));

    // 8. Receipt tamper: flipping a sealed full-weight digest is detected.
    inference::Receipt tampered = response.receipt;
    tampered.full_weight_stage_sha256 =
            tampered.full_weight_stage_sha256 == "none"
                    ? std::string(64, 'a')
                    : std::string(64, 'b');
    std::string tamper_reason;
    CHECK(!inference::verify_receipt(tampered, &tamper_reason));
    CHECK(tamper_reason == "RED:tamper");
}

void test_full_weight_adapter_bank_engine() {
    inference::EngineConfig config = make_config();
    config.hooks.full_weight_hooks.controller_verifier = engine_stage_verifier;
    inference::InferenceEngine engine;
    CHECK(engine.load(config) == inference::Code::Ok);
    CHECK(start_ready(engine));

    // The bank is a versioned, checksummed artifact on disk.
    const uint32_t H = 4;
    const uint32_t R = 2;
    const uint32_t P = 2;
    std::vector<double> a(static_cast<std::size_t>(P) * R * H);
    std::vector<double> b(static_cast<std::size_t>(P) * H * R);
    for (std::size_t i = 0; i < a.size(); ++i) a[i] = 0.05 * double((i % 3) + 1);
    for (std::size_t i = 0; i < b.size(); ++i) b[i] = 0.04 * double((i % 2) + 1);
    const auto bank_report = cyber_llama::loop_adapter::make_bank(
            4, H, 3, P, R, 0.7, a, b);
    CHECK(bank_report.ok());
    const std::string path = "/tmp/opencode/w13_loop_train2/engine_adapter_bank.txt";
    CHECK(cyber_llama::loop_adapter::save_bank_file(path, bank_report.bank).ok());

    // Opt-in: the path is loaded, verified and applied by the controller.
    inference::Request request = make_full_weight_request();
    request.full_weight.adapter_bank_path = path;
    inference::Response response = engine.generate(request);
    CHECK_MSG(response.ok(), response.detail);
    CHECK(response.full_weight.adapter_status == "OBSERVED");
    CHECK(response.full_weight.adapter_bank_sha256 ==
          bank_report.bank.bank_sha256);
    CHECK(response.full_weight.adapter_passes_applied ==
          response.full_weight.passes_executed);
    CHECK(response.full_weight.adapter_passes_applied > 0);

    // An already-installed bank that disagrees with the path is RED.
    inference::Request mismatch = make_full_weight_request();
    mismatch.full_weight.adapter_bank_path = path;
    mismatch.full_weight.controller.adapter_bank = bank_report.bank;
    mismatch.full_weight.controller.adapter_bank.bank_sha256 = std::string(64, 'a');
    inference::Response mismatch_response = engine.generate(mismatch);
    CHECK(mismatch_response.code == inference::Code::RedAdapter);
    CHECK(mismatch_response.detail == "RED:adapter-bank-path-mismatch");

    // Missing artifact -> typed NODATA, no tokens.
    inference::Request missing = make_full_weight_request();
    missing.full_weight.adapter_bank_path =
            "/tmp/opencode/w13_loop_train2/does_not_exist.bank";
    inference::Response missing_response = engine.generate(missing);
    CHECK(missing_response.code == inference::Code::NoDataMissingAdapter);
    CHECK(has_prefix(missing_response.detail, "NODATA:bank-missing"));
    CHECK(missing_response.tokens.empty());
}

} // namespace

int main() {
    test_status_tokens_and_scope();
    test_load_profile_health();
    test_valid_streaming_request();
    test_profile_codec_selection();
    test_matched_controls();
    test_determinism_and_tamper();
    test_fail_closed_gates();
    test_optional_stages();
    test_metrics_registry();
    test_loop_config_precedence();
    test_loop_matched_controls_and_eval_counts();
    test_loop_mode5_profile_alias_env();
    test_loop_invalid_config_fails_closed();
    test_loop_executor_hook();
    test_loop_adaptive_depth();
    test_loop_receipt_determinism_and_tamper();
    test_loop_kv_budget();
    test_loop_gates_preserved();
    test_workspace_status_and_scope();
    test_workspace_transfer_ledger();
    test_workspace_index_and_retrieval();
    test_workspace_web_seam();
    test_workspace_route_and_modes();
    test_workspace_native_reasoning_deduction();
    test_workspace_engine_integration();
    test_full_weight_engine_integration();
    test_full_weight_adapter_bank_engine();

    std::printf("inference_engine tests: %d passed, %d failed\n",
                g_runner.passed, g_runner.failed);
    return g_runner.failed == 0 ? 0 : 1;
}
