// -----------------------------------------------------------------------------
// Tests for the clean-room deterministic runtime-profile configuration store /
// validator prototype (R161). Synthetic fixtures only; classical CPU only; no
// quantum/accelerator/live-model claim. Compiles standalone with:
//   g++ -std=c++17 -O2 -Wall -Wextra -Werror -I include
//       src/cyber/runtime_profiles.cpp tests/cyber/test_runtime_profiles.cpp
// -----------------------------------------------------------------------------

#include "cyber_llama/runtime_profiles.hpp"

#include <cmath>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <limits>
#include <sstream>
#include <string>
#include <string_view>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

using namespace cyber_llama::runtime_profiles;

namespace {

int g_checks = 0;
int g_failures = 0;

void fail_line(int line, const std::string & message) {
    ++g_failures;
    std::cerr << "FAIL line " << line << ": " << message << "\n";
}

#define CHECK(cond)                                                               \
    do {                                                                          \
        ++g_checks;                                                               \
        if (!(cond)) {                                                            \
            fail_line(__LINE__, "CHECK failed: " #cond);                          \
        }                                                                         \
    } while (false)

#define CHECK_EQ(a, b)                                                            \
    do {                                                                          \
        ++g_checks;                                                               \
        if (!((a) == (b))) {                                                      \
            std::cerr << "FAIL line " << __LINE__ << ": " #a " == " #b "\n";      \
            std::cerr << "  left:  " << (a) << "\n";                              \
            std::cerr << "  right: " << (b) << "\n";                              \
            ++g_failures;                                                         \
        }                                                                         \
    } while (false)

void expect_error_at(int line, const Error & e, Status expected_status,
                     const std::string & token_prefix) {
    ++g_checks;
    const bool prefix_ok =
            e.token.size() >= token_prefix.size() &&
            e.token.compare(0u, token_prefix.size(), token_prefix) == 0u;
    if (e.status != expected_status || !prefix_ok) {
        std::ostringstream msg;
        msg << "expected status " << static_cast<int>(expected_status) << " token prefix '"
            << token_prefix << "', got status " << static_cast<int>(e.status)
            << " token '" << e.token << "' detail '" << e.detail << "'";
        fail_line(line, msg.str());
    }
}

#define EXPECT_ERR(err, st, tok) expect_error_at(__LINE__, (err), (st), (tok))

Document parse_ok_at(int line, std::string_view json, size_t max_bytes = kDefaultMaxFileBytes,
                     uint32_t max_depth = kDefaultMaxJsonDepth) {
    auto out = parse_document_json(json, max_bytes, max_depth);
    ++g_checks;
    if (!out.ok) {
        fail_line(line, "parse_document_json failed: " + out.error.token + " / " +
                                out.error.detail);
        return Document{};
    }
    return out.value;
}

#define PARSE_OK(json) parse_ok_at(__LINE__, (json))

ResolvedProfile resolve_ok_at(int line, const Document & doc,
                              const ResolveInputs & inputs = ResolveInputs{}) {
    auto out = resolve_profile(doc, inputs);
    ++g_checks;
    if (!out.ok) {
        fail_line(line, "resolve_profile failed: " + out.error.token + " / " +
                                out.error.detail);
        return ResolvedProfile{};
    }
    return out.value;
}

#define RESOLVE_OK(doc, inputs) resolve_ok_at(__LINE__, (doc), (inputs))

std::string scratch_path(const std::string & name) {
    return "/tmp/opencode/r161/" + std::to_string(static_cast<long long>(::getpid())) + "_" +
           name;
}

bool write_bytes_at(int line, const std::string & path, const std::string & content) {
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    ++g_checks;
    if (!out.is_open()) {
        fail_line(line, "cannot open scratch file for write: " + path);
        return false;
    }
    out.write(content.data(), static_cast<std::streamsize>(content.size()));
    const bool ok = static_cast<bool>(out);
    out.close();
    if (!ok) {
        fail_line(line, "cannot write scratch file: " + path);
    }
    return ok;
}

#define WRITE_FILE(path, content) write_bytes_at(__LINE__, (path), (content))

std::string read_bytes(const std::string & path) {
    std::ifstream in(path, std::ios::binary);
    if (!in.is_open()) {
        return std::string();
    }
    std::string data((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    return data;
}

std::string prov_layer(const ResolvedProfile & p, const std::string & key) {
    auto it = p.provenance.find(key);
    return it == p.provenance.end() ? std::string("<missing>") : std::string(layer_name(it->second.layer));
}

std::string prov_source(const ResolvedProfile & p, const std::string & key) {
    auto it = p.provenance.find(key);
    return it == p.provenance.end() ? std::string("<missing>") : it->second.source;
}

bool has_change(const std::vector<ProfileChange> & changes, const std::string & key,
                const Value & before, const Value & after) {
    for (const auto & c : changes) {
        if (c.key != key) {
            continue;
        }
        return c.before == before && c.after == after;
    }
    return false;
}

// ---------------------------------------------------------------------------
// 1. SHA-256 and execution-class honesty
// ---------------------------------------------------------------------------

void test_hash_and_scope() {
    CHECK_EQ(sha256_hex(""),
             std::string("e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"));
    CHECK_EQ(sha256_hex("abc"),
             std::string("ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"));
    CHECK_EQ(sha256_hex("abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"),
             std::string("248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"));
    CHECK_EQ(std::string(execution_class()), std::string("classical-cpu-deterministic"));
    CHECK(std::string(scope_note()).find("classical") != std::string::npos);
    CHECK(std::string(scope_note()).find("no quantum") != std::string::npos);
    CHECK(status_is_ok(Status::Ok));
    CHECK(status_is_nodata(Status::NoDataOutOfRange));
    CHECK(!status_is_nodata(Status::RedSecretRejected));
    CHECK(status_is_red(Status::RedDigestMismatch));
    CHECK(!status_is_red(Status::NoDataConflict));
}

// ---------------------------------------------------------------------------
// 2. Schema / defaults / named profiles
// ---------------------------------------------------------------------------

void test_defaults_and_schema() {
    const std::string manifest = schema_manifest_json();
    CHECK(manifest.find("\"schema_version\":1") != std::string::npos);
    CHECK(manifest.find("\"key\":\"loop.max_kv_ratio\"") != std::string::npos);
    CHECK(manifest.find("\"max\":1.250000") != std::string::npos);
    CHECK(manifest.find("\"key\":\"scheduler.vram_usable_fraction\"") != std::string::npos);
    CHECK(manifest.find("\"max\":0.880000") != std::string::npos);
    CHECK(is_known_setting_key("inference.n_ctx"));
    CHECK(is_known_setting_key("scheduler.quiet_hours_policy"));
    CHECK(is_known_setting_key("dola.enabled"));
    CHECK(!is_known_setting_key("scheduler.unknown_key"));
    CHECK_EQ(env_var_for_key("scheduler.max_parallel_sessions"),
             std::string("CYBER_LLAMA_PROFILE_SCHEDULER_MAX_PARALLEL_SESSIONS"));
    CHECK_EQ(env_var_for_key("nope"), std::string(""));

    const Document doc = PARSE_OK(R"({"schema_version":1})");
    const ResolvedProfile p = RESOLVE_OK(doc, ResolveInputs{});
    CHECK_EQ(p.settings.threads_decode, 8);
    CHECK_EQ(p.settings.threads_prefill, 8);
    CHECK_EQ(p.settings.n_ctx, 8192);
    CHECK_EQ(p.settings.n_batch, 2048);
    CHECK_EQ(p.settings.n_ubatch, 512);
    CHECK_EQ(p.settings.n_gpu_layers, 0);
    CHECK_EQ(p.settings.kv_cache_type, std::string("f16"));
    CHECK_EQ(p.settings.max_parallel_sessions, 8);
    CHECK_EQ(p.settings.chunk_prefill_tokens, 512);
    CHECK_EQ(p.settings.vram_headroom_bytes, 536870912LL);
    CHECK(std::fabs(p.settings.vram_usable_fraction - 0.88) < 1.0e-12);
    CHECK_EQ(p.settings.max_total_vram_bytes, 8589934592LL);
    CHECK_EQ(p.settings.quiet_start_hour, 21);
    CHECK_EQ(p.settings.quiet_end_hour, 9);
    CHECK_EQ(p.settings.quiet_hours_policy, std::string("fail_closed"));
    CHECK_EQ(p.settings.adaptive_tuner, std::string("off"));
    CHECK(!p.settings.loop_enabled);
    // Loop stays OFF by default; when opted in the defaults are the measured
    // quality-safe dial (alpha 0.01 parity, norm_match off, n_loops explicit).
    CHECK_EQ(p.settings.loop_mode, std::string("off"));
    CHECK_EQ(p.settings.loop_n_loops, 1);
    CHECK(std::fabs(p.settings.loop_alpha_0 - 0.01) < 1.0e-12);
    CHECK(std::fabs(p.settings.loop_decay_gamma - 0.9) < 1.0e-12);
    CHECK(!p.settings.loop_norm_match);
    CHECK(std::fabs(p.settings.loop_max_kv_ratio - 1.25) < 1.0e-12);
    CHECK(!p.settings.hop_enabled);
    CHECK_EQ(p.settings.steering_mode, std::string("off"));
    CHECK(!p.settings.dola_enabled);
    CHECK_EQ(p.settings.context_reserve_tokens, 512);
    const double zone_sum = p.settings.context_zone_a_ratio +
                            p.settings.context_zone_b_ratio +
                            p.settings.context_zone_c_ratio +
                            p.settings.context_zone_d_ratio;
    CHECK(std::fabs(zone_sum - 1.0) < 1.0e-9);
    CHECK_EQ(p.selected_profile, std::string("default"));
    CHECK(p.canonical_json.compare(0u, 32u, "{\"schema_version\":1,\"settings\":{") == 0u);
    CHECK_EQ(p.profile_sha256.size(), 64u);
    CHECK_EQ(p.receipt_sha256.size(), 64u);
    CHECK(prov_layer(p, "inference.n_ctx") == "default");
    CHECK(prov_source(p, "inference.n_ctx") == "code-default");
    std::string verify_err;
    CHECK(verify_profile(p, &verify_err));
    CHECK(verify_err.empty());

    const char * builtins[] = {"default", "balanced", "low-memory",
                               "latency", "quality", "cpu-safe"};
    for (const char * name : builtins) {
        ResolveInputs in;
        in.profile = name;
        const ResolvedProfile bp = RESOLVE_OK(doc, in);
        std::string e;
        CHECK(verify_profile(bp, &e));
        CHECK_EQ(bp.selected_profile, std::string(name));
    }
    ResolveInputs low;
    low.profile = "low-memory";
    const ResolvedProfile lp = RESOLVE_OK(doc, low);
    CHECK_EQ(lp.settings.n_ctx, 4096);
    CHECK_EQ(lp.settings.max_parallel_sessions, 1);
    CHECK_EQ(lp.settings.kv_cache_type, std::string("q4_0"));
    CHECK_EQ(lp.settings.context_reserve_tokens, 256);
    ResolveInputs qual;
    qual.profile = "quality";
    const ResolvedProfile qp = RESOLVE_OK(doc, qual);
    CHECK(qp.settings.loop_enabled);
    CHECK_EQ(qp.settings.loop_mode, std::string("heun_rk2_midpoint"));
    CHECK_EQ(qp.settings.loop_n_loops, 2);
    CHECK(!qp.settings.loop_norm_match);
    CHECK(std::fabs(qp.settings.loop_alpha_0 - 0.01) < 1.0e-12);
    CHECK(std::fabs(qp.settings.loop_decay_gamma - 0.9) < 1.0e-12);
    CHECK(qp.settings.hop_enabled);
    CHECK(qp.settings.dola_enabled);
    CHECK_EQ(qp.settings.context_reserve_tokens, 1024);
    CHECK(verify_profile(qp));

    ResolveInputs unknown;
    unknown.profile = "does-not-exist";
    auto uo = resolve_profile(doc, unknown);
    CHECK(!uo.ok);
    EXPECT_ERR(uo.error, Status::NoDataUnknownProfile,
               "NODATA:unknown-profile:does-not-exist");
}

// ---------------------------------------------------------------------------
// 3. Layered precedence, named profiles and model overrides
// ---------------------------------------------------------------------------

void test_precedence_and_overrides() {
    const Document doc = PARSE_OK(R"json({
      "schema_version": 1,
      "profile": "custom",
      "model": "qwen3.5-9b",
      "profiles": {
        "custom": {
          "inference.threads_decode": 6,
          "inference.n_ctx": 4096,
          "hop.enabled": false
        },
        "balanced": {
          "inference.threads_decode": 7
        }
      },
      "settings": {
        "inference.threads_decode": 5,
        "inference.top_p": 0.9
      },
      "model_overrides": {
        "qwen3.5-9b": {
          "inference.threads_decode": 4,
          "loop.enabled": true,
          "loop.n_loops": 2
        },
        "other-model": {
          "inference.threads_decode": 3
        }
      }
    })json");

    const ResolvedProfile base = RESOLVE_OK(doc, ResolveInputs{});
    CHECK_EQ(base.selected_profile, std::string("custom"));
    CHECK_EQ(base.selected_model, std::string("qwen3.5-9b"));
    CHECK_EQ(base.settings.threads_decode, 4); // model override > file settings > profile
    CHECK_EQ(base.settings.n_ctx, 4096);
    CHECK(std::fabs(base.settings.top_p - 0.9) < 1.0e-12);
    CHECK(base.settings.loop_enabled);
    CHECK_EQ(prov_layer(base, "inference.threads_decode"), "model-override");
    CHECK_EQ(prov_source(base, "inference.threads_decode"),
             std::string("model-override:qwen3.5-9b"));
    CHECK_EQ(prov_layer(base, "inference.n_ctx"), "named-profile");
    CHECK_EQ(prov_source(base, "inference.n_ctx"), std::string("file-profile:custom"));
    CHECK_EQ(prov_layer(base, "inference.top_p"), "file");
    CHECK_EQ(prov_source(base, "inference.top_p"), std::string("file-settings"));
    std::string err;
    CHECK(verify_profile(base, &err));

    ResolveInputs other;
    other.model = "other-model";
    const ResolvedProfile om = RESOLVE_OK(doc, other);
    CHECK_EQ(om.settings.threads_decode, 3);
    CHECK_EQ(prov_source(om, "inference.threads_decode"),
             std::string("model-override:other-model"));
    CHECK_EQ(om.settings.n_ctx, 4096);

    ResolveInputs unmatched;
    unmatched.model = "no-such-model";
    const ResolvedProfile um = RESOLVE_OK(doc, unmatched);
    CHECK_EQ(um.settings.threads_decode, 5);
    CHECK_EQ(prov_layer(um, "inference.threads_decode"), "file");

    // Env overrides model override; explicit request overrides env.
    ResolveInputs env_in;
    env_in.env["CYBER_LLAMA_PROFILE_INFERENCE_THREADS_DECODE"] = "12";
    const ResolvedProfile ep = RESOLVE_OK(doc, env_in);
    CHECK_EQ(ep.settings.threads_decode, 12);
    CHECK_EQ(prov_layer(ep, "inference.threads_decode"), "env");
    CHECK_EQ(prov_source(ep, "inference.threads_decode"),
             std::string("env:CYBER_LLAMA_PROFILE_INFERENCE_THREADS_DECODE"));
    CHECK_EQ(ep.settings.top_p, base.settings.top_p); // untouched file value
    CHECK(verify_profile(ep, &err));

    env_in.request_patch["inference.threads_decode"] = make_int(16);
    const ResolvedProfile rp = RESOLVE_OK(doc, env_in);
    CHECK_EQ(rp.settings.threads_decode, 16);
    CHECK_EQ(prov_layer(rp, "inference.threads_decode"), "request");
    CHECK_EQ(prov_source(rp, "inference.threads_decode"), std::string("request"));

    // Request-selected profile overrides document selection; file profile patch
    // layers over built-in profile of the same name.
    ResolveInputs sel;
    sel.profile = "balanced";
    sel.model = "no-such-model"; // no override
    const ResolvedProfile sp = RESOLVE_OK(doc, sel);
    CHECK_EQ(sp.selected_profile, std::string("balanced"));
    CHECK_EQ(sp.settings.threads_decode, 5); // file settings layer wins over named profile
    CHECK_EQ(sp.settings.n_gpu_layers, 99);  // built-in balanced
    CHECK_EQ(prov_source(sp, "inference.n_gpu_layers"),
             std::string("builtin-profile:balanced"));

    const Document doc2 = PARSE_OK(R"json({
      "schema_version": 1,
      "profile": "balanced",
      "profiles": {"balanced": {"inference.threads_decode": 7}}
    })json");
    const ResolvedProfile bp2 = RESOLVE_OK(doc2, ResolveInputs{});
    CHECK_EQ(bp2.settings.threads_decode, 7);
    CHECK_EQ(prov_source(bp2, "inference.threads_decode"),
             std::string("file-profile:balanced"));
    CHECK_EQ(prov_source(bp2, "inference.n_gpu_layers"),
             std::string("builtin-profile:balanced"));

    // Explicit request profile selection.
    ResolveInputs psel;
    psel.profile = "quality";
    const ResolvedProfile qp = RESOLVE_OK(doc, psel);
    CHECK_EQ(qp.selected_profile, std::string("quality"));
    CHECK(qp.settings.loop_enabled);

    // Provenance is bound into the receipt: same values, different source ->
    // same profile digest, different receipt digest.
    const Document same_a = PARSE_OK(
            R"json({"schema_version":1,"settings":{"inference.threads_decode":6}})json");
    const ResolvedProfile pa = RESOLVE_OK(same_a, ResolveInputs{});
    ResolveInputs req_b;
    req_b.request_patch["inference.threads_decode"] = make_int(6);
    const ResolvedProfile pb = RESOLVE_OK(PARSE_OK(R"({"schema_version":1})"), req_b);
    CHECK_EQ(pa.profile_sha256, pb.profile_sha256);
    CHECK(pa.receipt_sha256 != pb.receipt_sha256);
}

// ---------------------------------------------------------------------------
// 4. Validation: unknown/unsafe/type/range/enum/non-finite/conflict/secret
// ---------------------------------------------------------------------------

void test_validation_rejections() {
    const Document base_doc = PARSE_OK(R"({"schema_version":1})");

    // Unknown key (request patch and file settings).
    {
        ResolveInputs in;
        in.request_patch["scheduler.nope"] = make_int(1);
        auto o = resolve_profile(base_doc, in);
        CHECK(!o.ok);
        EXPECT_ERR(o.error, Status::NoDataUnknownKey, "NODATA:unknown-key:scheduler.nope");

        auto po = parse_document_json(
                R"({"schema_version":1,"settings":{"scheduler.nope":1}})");
        CHECK(!po.ok);
        EXPECT_ERR(po.error, Status::NoDataUnknownKey, "NODATA:unknown-key:scheduler.nope");
    }
    // Unsafe / experimental / quantum unknown keys fail RED.
    {
        ResolveInputs in;
        in.request_patch["unsafe.bypass_quiet_hours"] = make_bool(true);
        auto o = resolve_profile(base_doc, in);
        CHECK(!o.ok);
        EXPECT_ERR(o.error, Status::RedUnsafeOption,
                   "RED:unsafe-option:unsafe.bypass_quiet_hours");

        auto po = parse_document_json(
                R"({"schema_version":1,"settings":{"experimental.kernel":true}})");
        CHECK(!po.ok);
        EXPECT_ERR(po.error, Status::RedUnsafeOption, "RED:unsafe-option:experimental.kernel");

        auto qo = parse_document_json(
                R"({"schema_version":1,"settings":{"quantum.advantage":true}})");
        CHECK(!qo.ok);
        EXPECT_ERR(qo.error, Status::RedUnsafeOption, "RED:unsafe-option:quantum.advantage");
    }
    // Type mismatches.
    {
        ResolveInputs in;
        in.request_patch["inference.n_ctx"] = make_string("8192");
        auto o = resolve_profile(base_doc, in);
        CHECK(!o.ok);
        EXPECT_ERR(o.error, Status::NoDataTypeMismatch,
                   "NODATA:type-mismatch:inference.n_ctx");

        ResolveInputs bn;
        bn.request_patch["inference.flash_attn"] = make_int(1);
        auto ob = resolve_profile(base_doc, bn);
        CHECK(!ob.ok);
        EXPECT_ERR(ob.error, Status::NoDataTypeMismatch,
                   "NODATA:type-mismatch:inference.flash_attn");

        ResolveInputs fr;
        fr.request_patch["inference.n_ctx"] = make_double(4096.5);
        auto of = resolve_profile(base_doc, fr);
        CHECK(!of.ok);
        EXPECT_ERR(of.error, Status::NoDataTypeMismatch,
                   "NODATA:type-mismatch:inference.n_ctx");

        auto pj = parse_document_json(
                R"({"schema_version":1,"settings":{"inference.n_ctx":"4096"}})");
        CHECK(!pj.ok);
        EXPECT_ERR(pj.error, Status::NoDataTypeMismatch,
                   "NODATA:type-mismatch:inference.n_ctx");

        auto pj2 = parse_document_json(
                R"({"schema_version":1,"settings":{"inference.n_ctx":1.5}})");
        CHECK(!pj2.ok);
        EXPECT_ERR(pj2.error, Status::NoDataTypeMismatch,
                   "NODATA:type-mismatch:inference.n_ctx");

        auto pj3 = parse_document_json(
                R"({"schema_version":1,"settings":{"inference.n_ctx":null}})");
        CHECK(!pj3.ok);
        EXPECT_ERR(pj3.error, Status::NoDataTypeMismatch,
                   "NODATA:type-mismatch:inference.n_ctx");

        auto pj4 = parse_document_json(
                R"({"schema_version":1,"settings":{"inference.n_ctx":[1,2]}})");
        CHECK(!pj4.ok);
        EXPECT_ERR(pj4.error, Status::NoDataTypeMismatch,
                   "NODATA:type-mismatch:inference.n_ctx");
    }
    // Range bounds, including the hard 1.25x KV ratio and 0.88 VRAM fraction.
    {
        auto check_range = [&](const std::string & key, const Value & val,
                               const std::string & expected_token) {
            ResolveInputs in;
            in.request_patch[key] = val;
            auto o = resolve_profile(base_doc, in);
            CHECK(!o.ok);
            EXPECT_ERR(o.error, Status::NoDataOutOfRange, expected_token);
        };
        check_range("scheduler.vram_usable_fraction", make_double(0.89),
                    "NODATA:out-of-range:scheduler.vram_usable_fraction");
        check_range("scheduler.vram_usable_fraction", make_double(0.49),
                    "NODATA:out-of-range:scheduler.vram_usable_fraction");
        check_range("scheduler.max_parallel_sessions", make_int(9),
                    "NODATA:out-of-range:scheduler.max_parallel_sessions");
        check_range("scheduler.max_parallel_sessions", make_int(0),
                    "NODATA:out-of-range:scheduler.max_parallel_sessions");
        check_range("scheduler.quiet_start_hour", make_int(24),
                    "NODATA:out-of-range:scheduler.quiet_start_hour");
        check_range("scheduler.quiet_start_hour", make_int(-1),
                    "NODATA:out-of-range:scheduler.quiet_start_hour");
        check_range("scheduler.max_total_vram_bytes", make_int(8589934593LL),
                    "NODATA:out-of-range:scheduler.max_total_vram_bytes");
        check_range("scheduler.vram_headroom_bytes", make_int(536870911LL),
                    "NODATA:out-of-range:scheduler.vram_headroom_bytes");
        check_range("loop.max_kv_ratio", make_double(1.250001),
                    "NODATA:out-of-range:loop.max_kv_ratio");
        check_range("loop.max_kv_ratio", make_double(1.26),
                    "NODATA:out-of-range:loop.max_kv_ratio");
        check_range("inference.threads_decode", make_int(0),
                    "NODATA:out-of-range:inference.threads_decode");
        check_range("loop.core_start", make_int(1025),
                    "NODATA:out-of-range:loop.core_start");

        // Boundary values are accepted.
        ResolveInputs okb;
        okb.request_patch["loop.max_kv_ratio"] = make_double(1.25);
        okb.request_patch["scheduler.vram_usable_fraction"] = make_double(0.88);
        okb.request_patch["scheduler.max_parallel_sessions"] = make_int(8);
        okb.request_patch["loop.enabled"] = make_bool(true);
        okb.request_patch["loop.n_loops"] = make_int(2);
        auto ok = resolve_profile(base_doc, okb);
        CHECK(ok.ok);
        if (ok.ok) {
            CHECK(std::fabs(ok.value.settings.loop_max_kv_ratio - 1.25) < 1.0e-12);
            CHECK(verify_profile(ok.value));
        }
    }
    // Non-finite typed input.
    {
        ResolveInputs nan_in;
        nan_in.request_patch["inference.temperature"] = make_double(
                std::numeric_limits<double>::quiet_NaN());
        auto on = resolve_profile(base_doc, nan_in);
        CHECK(!on.ok);
        EXPECT_ERR(on.error, Status::NoDataNonFinite,
                   "NODATA:non-finite:inference.temperature");

        ResolveInputs inf_in;
        inf_in.request_patch["inference.temperature"] = make_double(
                std::numeric_limits<double>::infinity());
        auto oi = resolve_profile(base_doc, inf_in);
        CHECK(!oi.ok);
        EXPECT_ERR(oi.error, Status::NoDataNonFinite,
                   "NODATA:non-finite:inference.temperature");
    }
    // Invalid enum values.
    {
        auto check_enum = [&](const std::string & key, const std::string & val) {
            ResolveInputs in;
            in.request_patch[key] = make_string(val);
            auto o = resolve_profile(base_doc, in);
            CHECK(!o.ok);
            EXPECT_ERR(o.error, Status::NoDataInvalidEnum, "NODATA:invalid-enum:" + key);
        };
        check_enum("inference.kv_cache_type", "q2_k");
        check_enum("scheduler.quiet_hours_policy", "permissive");
        check_enum("scheduler.adaptive_tuner", "always");
        check_enum("steering.mode", "add");
    }
    // Cross-field conflicts.
    {
        struct ConflictCase {
            Patch patch;
            std::string token;
        };
        std::vector<ConflictCase> cases;
        {
            Patch p;
            p["context.zone_a_ratio"] = make_double(0.5);
            cases.push_back({p, "NODATA:conflict:context-zone-ratios-sum"});
        }
        {
            Patch p;
            p["inference.n_ctx"] = make_int(4096);
            p["context.reserve_tokens"] = make_int(4096);
            cases.push_back({p, "NODATA:conflict:context-reserve-vs-ctx"});
        }
        {
            Patch p;
            p["inference.n_batch"] = make_int(256);
            p["inference.n_ubatch"] = make_int(512);
            cases.push_back({p, "NODATA:conflict:ubatch-exceeds-batch"});
        }
        {
            Patch p;
            p["loop.enabled"] = make_bool(true);
            cases.push_back({p, "NODATA:conflict:loop-enabled-needs-n-loops"});
        }
        {
            Patch p;
            p["loop.enabled"] = make_bool(true);
            p["loop.n_loops"] = make_int(2);
            p["loop.core_start"] = make_int(10);
            cases.push_back({p, "NODATA:conflict:loop-core-bounds"});
        }
        {
            Patch p;
            p["loop.core_start"] = make_int(20);
            p["loop.core_end"] = make_int(10);
            cases.push_back({p, "NODATA:conflict:loop-core-bounds"});
        }
        {
            Patch p;
            p["hop.rms_ratio_min"] = make_double(1.0);
            p["hop.rms_ratio_max"] = make_double(1.0);
            cases.push_back({p, "NODATA:conflict:hop-rms-bounds"});
        }
        {
            Patch p;
            p["hop.enabled"] = make_bool(true);
            p["hop.min_delta_cos"] = make_double(0.0);
            cases.push_back({p, "NODATA:conflict:hop-min-delta-cos"});
        }
        {
            Patch p;
            p["steering.mode"] = make_string("soft_prefix");
            cases.push_back({p, "NODATA:conflict:steering-active-strength"});
        }
        {
            Patch p;
            p["steering.mode"] = make_string("soft_prefix");
            p["steering.strength"] = make_double(0.5);
            p["steering.layer_start"] = make_int(2);
            p["steering.layer_end"] = make_int(2);
            cases.push_back({p, "NODATA:conflict:steering-active-layers"});
        }
        {
            Patch p;
            p["steering.strength"] = make_double(0.5);
            cases.push_back({p, "NODATA:conflict:steering-off-bounds"});
        }
        {
            Patch p;
            p["steering.layer_start"] = make_int(0);
            cases.push_back({p, "NODATA:conflict:steering-off-bounds"});
        }
        {
            Patch p;
            p["dola.enabled"] = make_bool(true);
            p["dola.alpha"] = make_double(0.0);
            cases.push_back({p, "NODATA:conflict:dola-enabled-alpha"});
        }
        {
            Patch p;
            p["dola.enabled"] = make_bool(true);
            p["dola.early_exit_layer"] = make_int(0);
            cases.push_back({p, "NODATA:conflict:dola-enabled-layer"});
        }
        {
            Patch p;
            p["scheduler.quiet_hours_policy"] = make_string("override");
            p["scheduler.adaptive_tuner"] = make_string("bounded");
            cases.push_back({p, "NODATA:conflict:adaptive-tuner-quiet-policy"});
        }
        for (const auto & c : cases) {
            ResolveInputs in;
            in.request_patch = c.patch;
            auto o = resolve_profile(base_doc, in);
            CHECK(!o.ok);
            EXPECT_ERR(o.error, Status::NoDataConflict, c.token);
        }
        // Valid steering and DoLa configurations are accepted.
        ResolveInputs ok_in;
        ok_in.request_patch["steering.mode"] = make_string("residual_add");
        ok_in.request_patch["steering.strength"] = make_double(0.5);
        ok_in.request_patch["steering.layer_start"] = make_int(4);
        ok_in.request_patch["steering.layer_end"] = make_int(12);
        ok_in.request_patch["dola.enabled"] = make_bool(true);
        ok_in.request_patch["dola.alpha"] = make_double(0.4);
        ok_in.request_patch["dola.early_exit_layer"] = make_int(16);
        auto okr = resolve_profile(base_doc, ok_in);
        CHECK(okr.ok);
        if (okr.ok) {
            CHECK(verify_profile(okr.value));
        }
    }
    // Secrets are rejected RED and never echoed.
    {
        ResolveInputs sk;
        sk.request_patch["inference.api_key"] = make_string("anything");
        auto osk = resolve_profile(base_doc, sk);
        CHECK(!osk.ok);
        EXPECT_ERR(osk.error, Status::RedSecretRejected, "RED:secret-rejected");
        CHECK(osk.error.token.find("anything") == std::string::npos);

        ResolveInputs sv;
        sv.request_patch["inference.kv_cache_type"] = make_string("sk-topsecret-123");
        auto osv = resolve_profile(base_doc, sv);
        CHECK(!osv.ok);
        EXPECT_ERR(osv.error, Status::RedSecretRejected,
                   "RED:secret-rejected:inference.kv_cache_type");
        CHECK(osv.error.token.find("topsecret") == std::string::npos);
        CHECK(osv.error.detail.find("topsecret") == std::string::npos);
        CHECK(osv.error.key.find("topsecret") == std::string::npos);

        auto pj = parse_document_json(R"json({
          "schema_version": 1,
          "settings": {"inference.threads_decode": 4},
          "api_key": "sk-topsecret-json"
        })json");
        CHECK(!pj.ok);
        EXPECT_ERR(pj.error, Status::RedSecretRejected, "RED:secret-rejected");
        CHECK(pj.error.token.find("topsecret") == std::string::npos);
        CHECK(pj.error.detail.find("topsecret") == std::string::npos);

        auto pj2 = parse_document_json(R"json({
          "schema_version": 1,
          "model": "sk-topsecret-model"
        })json");
        CHECK(!pj2.ok);
        EXPECT_ERR(pj2.error, Status::RedSecretRejected, "RED:secret-rejected");
        CHECK(pj2.error.detail.find("topsecret") == std::string::npos);

        auto pj3 = parse_document_json(R"json({
          "schema_version": 1,
          "profile": "Bearer topsecret"
        })json");
        CHECK(!pj3.ok);
        EXPECT_ERR(pj3.error, Status::RedSecretRejected, "RED:secret-rejected");

        // Env var named like a secret is rejected; unrelated secret env is ignored.
        ResolveInputs ev;
        ev.env["CYBER_LLAMA_PROFILE_API_KEY"] = "topsecret";
        auto oev = resolve_profile(base_doc, ev);
        CHECK(!oev.ok);
        EXPECT_ERR(oev.error, Status::RedSecretRejected, "RED:secret-rejected");
        CHECK(oev.error.token.find("topsecret") == std::string::npos);

        ResolveInputs unrel;
        unrel.env["OPENAI_API_KEY"] = "sk-topsecret-unrelated";
        unrel.env["GITHUB_TOKEN"] = "ghp_topsecret";
        const ResolvedProfile ipped = RESOLVE_OK(base_doc, unrel);
        CHECK(verify_profile(ipped));

        // Normal model/profile identifiers are not false-positive secrets.
        const Document ok_model = PARSE_OK(R"json({
          "schema_version": 1,
          "profile": "quality",
          "model": "task-model"
        })json");
        CHECK_EQ(ok_model.model, std::string("task-model"));
        CHECK(verify_profile(RESOLVE_OK(ok_model, ResolveInputs{})));
    }
}

// ---------------------------------------------------------------------------
// 5. Read-only JSON-subset file loading and caps
// ---------------------------------------------------------------------------

void test_file_loader_and_parser_caps() {
    // Valid read-only scratch file; contents unchanged after load.
    const std::string valid_path = scratch_path("valid.json");
    const std::string valid_json = R"json({
      "schema_version": 1,
      "profile": "latency",
      "settings": {"inference.threads_decode": 6}
    })json";
    CHECK(WRITE_FILE(valid_path, valid_json));
    CHECK(::chmod(valid_path.c_str(), 0444) == 0);
    auto loaded = load_document_file(valid_path);
    CHECK(loaded.ok);
    if (loaded.ok) {
        CHECK_EQ(loaded.value.profile, std::string("latency"));
        CHECK_EQ(loaded.value.origin, valid_path);
        const ResolvedProfile p = RESOLVE_OK(loaded.value, ResolveInputs{});
        CHECK_EQ(p.settings.threads_decode, 6);
        CHECK_EQ(p.settings.n_gpu_layers, 99); // built-in latency
        CHECK(verify_profile(p));
    }
    CHECK_EQ(read_bytes(valid_path), valid_json);
    CHECK(::chmod(valid_path.c_str(), 0644) == 0);
    std::remove(valid_path.c_str());

    // Missing file -> unreadable.
    {
        auto o = load_document_file(scratch_path("does_not_exist.json"));
        CHECK(!o.ok);
        EXPECT_ERR(o.error, Status::NoDataFileUnreadable, "NODATA:file-unreadable");
    }
    // Truncated file / string.
    {
        const std::string p_trunc = scratch_path("trunc.json");
        CHECK(WRITE_FILE(p_trunc, R"({"schema_version":1,"settings":{"inference.n_ctx":4096)"));
        auto o = load_document_file(p_trunc);
        CHECK(!o.ok);
        EXPECT_ERR(o.error, Status::NoDataTruncated, "NODATA:truncated");
        std::remove(p_trunc.c_str());

        auto ts = parse_document_json(R"({"schema_version":1,"profile":"qual)");
        CHECK(!ts.ok);
        EXPECT_ERR(ts.error, Status::NoDataTruncated, "NODATA:truncated");
    }
    // Malformed syntax and trailing bytes.
    {
        auto p1 = parse_document_json(R"({"schema_version":1,"settings":{]})");
        CHECK(!p1.ok);
        EXPECT_ERR(p1.error, Status::NoDataParseError, "NODATA:parse-error");

        auto p2 = parse_document_json(R"({"schema_version":1,"settings":{"inference.n_ctx":4096,}})");
        CHECK(!p2.ok);
        EXPECT_ERR(p2.error, Status::NoDataParseError, "NODATA:parse-error");

        auto p3 = parse_document_json(R"({"schema_version":1} trailing)");
        CHECK(!p3.ok);
        EXPECT_ERR(p3.error, Status::NoDataParseError, "NODATA:parse-error");

        auto p4 = parse_document_json(R"({"schema_version":01})");
        CHECK(!p4.ok);
        EXPECT_ERR(p4.error, Status::NoDataParseError, "NODATA:parse-error");

        auto p5 = parse_document_json(R"({"schema_version":1,"profile":"\q"})");
        CHECK(!p5.ok);
        EXPECT_ERR(p5.error, Status::NoDataParseError, "NODATA:parse-error");

        auto p6 = parse_document_json(R"({"schema_version":1,"profile":"\uD800"})");
        CHECK(!p6.ok);
        EXPECT_ERR(p6.error, Status::NoDataParseError, "NODATA:parse-error");
    }
    // Duplicate keys, missing version, unsupported version.
    {
        auto d = parse_document_json(R"json({
          "schema_version": 1,
          "settings": {"inference.n_ctx": 4096, "inference.n_ctx": 8192}
        })json");
        CHECK(!d.ok);
        EXPECT_ERR(d.error, Status::NoDataDuplicateKey,
                   "NODATA:duplicate-key:inference.n_ctx");

        auto m = parse_document_json(R"({})");
        CHECK(!m.ok);
        EXPECT_ERR(m.error, Status::NoDataMissingKey, "NODATA:missing-key:schema_version");

        auto v = parse_document_json(R"({"schema_version":2})");
        CHECK(!v.ok);
        EXPECT_ERR(v.error, Status::NoDataUnsupportedVersion,
                   "NODATA:unsupported-version:schema_version");

        auto vt = parse_document_json(R"({"schema_version":"1"})");
        CHECK(!vt.ok);
        EXPECT_ERR(vt.error, Status::NoDataTypeMismatch,
                   "NODATA:type-mismatch:schema_version");
    }
    // Size caps: configured cap and default 64 KiB cap.
    {
        auto small = parse_document_json(R"({"schema_version":1})", 8u);
        CHECK(!small.ok);
        EXPECT_ERR(small.error, Status::NoDataFileTooLarge, "NODATA:file-too-large");

        auto zero = parse_document_json(R"({"schema_version":1})", 0u);
        CHECK(!zero.ok);
        EXPECT_ERR(zero.error, Status::NoDataInvalidArgument, "NODATA:invalid-argument:max_bytes");

        const std::string big_path = scratch_path("big.json");
        const std::string big = R"({"schema_version":1})" + std::string(70000u, ' ');
        CHECK(WRITE_FILE(big_path, big));
        auto big_o = load_document_file(big_path);
        CHECK(!big_o.ok);
        EXPECT_ERR(big_o.error, Status::NoDataFileTooLarge, "NODATA:file-too-large");

        auto cap_o = load_document_file(big_path, 64u);
        CHECK(!cap_o.ok);
        EXPECT_ERR(cap_o.error, Status::NoDataFileTooLarge, "NODATA:file-too-large");
        std::remove(big_path.c_str());
    }
    // Nesting depth cap.
    {
        auto deep = parse_document_json(R"({"a":{"b":{"c":{"d":1}}}})", kDefaultMaxFileBytes, 3u);
        CHECK(!deep.ok);
        EXPECT_ERR(deep.error, Status::NoDataDepthExceeded, "NODATA:depth-exceeded");

        auto zero_depth = parse_document_json(R"({"schema_version":1})", kDefaultMaxFileBytes, 0u);
        CHECK(!zero_depth.ok);
        EXPECT_ERR(zero_depth.error, Status::NoDataInvalidArgument,
                   "NODATA:invalid-argument:max_depth");
    }
    // Whitespace/newline formatting and valid scalar JSON are accepted.
    {
        auto pretty = parse_document_json("{\n\t\"schema_version\" : 1 ,\n"
                                          "\t\"settings\" : { \"inference.n_ctx\" : 4096 }\n}");
        CHECK(pretty.ok);
        if (pretty.ok) {
            const ResolvedProfile p = RESOLVE_OK(pretty.value, ResolveInputs{});
            CHECK_EQ(p.settings.n_ctx, 4096);
        }
    }
}

// ---------------------------------------------------------------------------
// 6. Canonical determinism and tamper verification
// ---------------------------------------------------------------------------

void test_canonical_and_tamper() {
    const Document doc_a = PARSE_OK(
            R"({"schema_version":1,"settings":{"inference.n_ctx":4096,"inference.threads_decode":4}})");
    const Document doc_b = PARSE_OK(
            "{\n \"settings\": {\"inference.threads_decode\": 4, \"inference.n_ctx\": 4096},\n"
            " \"schema_version\": 1\n}");
    const ResolvedProfile a = RESOLVE_OK(doc_a, ResolveInputs{});
    const ResolvedProfile b = RESOLVE_OK(doc_b, ResolveInputs{});
    CHECK_EQ(a.canonical_json, b.canonical_json);
    CHECK_EQ(a.profile_sha256, b.profile_sha256);
    CHECK_EQ(a.receipt_sha256, b.receipt_sha256);
    CHECK_EQ(a.canonical_json, canonical_profile_json(a));
    CHECK_EQ(a.profile_sha256, compute_profile_sha256(a.settings));
    CHECK_EQ(a.receipt_sha256, compute_receipt_sha256(a));
    CHECK(a.canonical_json.find("0.700000") != std::string::npos); // fixed 6 decimals
    // Canonical keys are sorted.
    const size_t pos_context = a.canonical_json.find("\"context.prefix_cache_entries\"");
    const size_t pos_dola = a.canonical_json.find("\"dola.alpha\"");
    const size_t pos_inf = a.canonical_json.find("\"inference.n_ctx\"");
    const size_t pos_sched = a.canonical_json.find("\"scheduler.max_parallel_sessions\"");
    CHECK(pos_context != std::string::npos && pos_dola != std::string::npos &&
          pos_inf != std::string::npos && pos_sched != std::string::npos);
    CHECK(pos_context < pos_dola && pos_dola < pos_inf && pos_inf < pos_sched);
    // Receipt binds producer/judge separation honestly.
    const std::string receipt_json = canonical_receipt_json(a);
    CHECK(receipt_json.find("\"producer_plane\":\"runtime_profiles\"") != std::string::npos);
    CHECK(receipt_json.find("\"judge_plane\":\"unassigned\"") != std::string::npos);
    CHECK(receipt_json.find("\"status\":\"OK\"") != std::string::npos);

    std::string err;
    CHECK(verify_profile(a, &err));
    {
        ResolvedProfile t = a;
        t.settings.n_ctx += 1;
        err.clear();
        CHECK(!verify_profile(t, &err));
        CHECK(err.compare(0u, 19u, "RED:digest-mismatch") == 0u);
    }
    {
        ResolvedProfile t = a;
        t.canonical_json[0] = 'X';
        err.clear();
        CHECK(!verify_profile(t, &err));
        CHECK(err.compare(0u, 19u, "RED:digest-mismatch") == 0u);
    }
    {
        ResolvedProfile t = a;
        t.profile_sha256[0] = (t.profile_sha256[0] == '0') ? '1' : '0';
        err.clear();
        CHECK(!verify_profile(t, &err));
        CHECK(err.find("profile-sha256") != std::string::npos);
    }
    {
        ResolvedProfile t = a;
        t.receipt_sha256[0] = (t.receipt_sha256[0] == '0') ? '1' : '0';
        err.clear();
        CHECK(!verify_profile(t, &err));
        CHECK(err.find("receipt-sha256") != std::string::npos);
    }
    {
        ResolvedProfile t = a;
        t.provenance["inference.n_ctx"].source = "tampered-source";
        err.clear();
        CHECK(!verify_profile(t, &err));
        CHECK(err.compare(0u, 19u, "RED:digest-mismatch") == 0u);
    }
    {
        ResolvedProfile t = a;
        t.provenance.erase("inference.n_ctx");
        err.clear();
        CHECK(!verify_profile(t, &err));
        CHECK(err.compare(0u, 19u, "RED:digest-mismatch") == 0u);
    }
    {
        // Recompute profile digest after mutating settings, but not receipt:
        // the receipt still binds provenance/digest chain and fails.
        ResolvedProfile t = a;
        t.settings.n_ctx += 1;
        t.canonical_json = canonical_settings_json(t.settings);
        t.profile_sha256 = compute_profile_sha256(t.settings);
        err.clear();
        CHECK(!verify_profile(t, &err));
        CHECK(err.find("receipt-sha256") != std::string::npos);
        // Fully recomputed digests are internally consistent (digest only, not
        // an authentication key; see limitations).
        t.receipt_sha256 = compute_receipt_sha256(t);
        CHECK(verify_profile(t));
    }
}

// ---------------------------------------------------------------------------
// 7. Quiet-hours / dev-mode policy gate
// ---------------------------------------------------------------------------

void test_quiet_hours_policy() {
    const Document base_doc = PARSE_OK(R"({"schema_version":1})");
    const ResolvedProfile def = RESOLVE_OK(base_doc, ResolveInputs{});

    {
        QuietDecision d = evaluate_quiet_hours(def, 20);
        CHECK(d.ok && d.allowed && !d.in_quiet_window);
        CHECK_EQ(d.token, std::string("OK"));

        d = evaluate_quiet_hours(def, 21);
        CHECK(d.ok && !d.allowed && d.in_quiet_window);
        CHECK_EQ(d.token, std::string("NODATA:local-model-forbidden-quiet-hours"));

        d = evaluate_quiet_hours(def, 3);
        CHECK(d.ok && !d.allowed && d.in_quiet_window);
        CHECK_EQ(d.token, std::string("NODATA:local-model-forbidden-quiet-hours"));

        d = evaluate_quiet_hours(def, 8);
        CHECK(d.ok && !d.allowed && d.in_quiet_window);

        d = evaluate_quiet_hours(def, 9);
        CHECK(d.ok && d.allowed && !d.in_quiet_window);
        CHECK_EQ(d.token, std::string("OK"));

        d = evaluate_quiet_hours(def, -1);
        CHECK(!d.ok && !d.allowed);
        CHECK_EQ(d.token, std::string("NODATA:invalid-local-hour"));

        d = evaluate_quiet_hours(def, 24);
        CHECK(!d.ok && !d.allowed);
        CHECK_EQ(d.token, std::string("NODATA:invalid-local-hour"));
    }

    // start == end disables the window.
    ResolveInputs disabled;
    disabled.request_patch["scheduler.quiet_start_hour"] = make_int(5);
    disabled.request_patch["scheduler.quiet_end_hour"] = make_int(5);
    const ResolvedProfile dp = RESOLVE_OK(base_doc, disabled);
    {
        QuietDecision d = evaluate_quiet_hours(dp, 5);
        CHECK(d.ok && d.allowed && !d.in_quiet_window);
        CHECK_EQ(d.token, std::string("OK"));
    }

    // Custom midnight-wrap window.
    ResolveInputs custom;
    custom.request_patch["scheduler.quiet_start_hour"] = make_int(22);
    custom.request_patch["scheduler.quiet_end_hour"] = make_int(6);
    const ResolvedProfile cp = RESOLVE_OK(base_doc, custom);
    {
        CHECK(evaluate_quiet_hours(cp, 21).allowed);
        CHECK(evaluate_quiet_hours(cp, 22).in_quiet_window);
        CHECK(evaluate_quiet_hours(cp, 5).in_quiet_window);
        CHECK(evaluate_quiet_hours(cp, 6).allowed);
    }

    // Explicit request override: distinct token, receipted, allowed.
    ResolveInputs ov;
    ov.request_patch["scheduler.quiet_hours_policy"] = make_string("override");
    const ResolvedProfile ovp = RESOLVE_OK(base_doc, ov);
    CHECK_EQ(ovp.settings.quiet_hours_policy, std::string("override"));
    CHECK_EQ(prov_layer(ovp, "scheduler.quiet_hours_policy"), "request");
    CHECK(verify_profile(ovp));
    {
        QuietDecision d = evaluate_quiet_hours(ovp, 23);
        CHECK(d.ok && d.allowed && d.in_quiet_window);
        CHECK_EQ(d.token, std::string("OK:sleep-window-override"));
    }

    // Dev mode via legacy env; invalid env fails closed (typed, not default).
    {
        ResolveInputs ev;
        ev.env["CYBER_LLAMA_DEV_MODE"] = "1";
        const ResolvedProfile ep = RESOLVE_OK(base_doc, ev);
        CHECK_EQ(ep.settings.quiet_hours_policy, std::string("dev_mode"));
        CHECK_EQ(prov_layer(ep, "scheduler.quiet_hours_policy"), "env");
        CHECK_EQ(prov_source(ep, "scheduler.quiet_hours_policy"),
                 std::string("legacy-env:CYBER_LLAMA_DEV_MODE"));
        CHECK(verify_profile(ep));
        QuietDecision d = evaluate_quiet_hours(ep, 23);
        CHECK(d.ok && d.allowed && d.in_quiet_window);
        CHECK_EQ(d.token, std::string("OK:dev-mode"));

        ResolveInputs ev_off;
        ev_off.env["CYBER_LLAMA_DEV_MODE"] = "0";
        const ResolvedProfile ep_off = RESOLVE_OK(base_doc, ev_off);
        CHECK_EQ(ep_off.settings.quiet_hours_policy, std::string("fail_closed"));
        CHECK(!evaluate_quiet_hours(ep_off, 23).allowed);

        ResolveInputs ev_bad;
        ev_bad.env["CYBER_LLAMA_DEV_MODE"] = "maybe";
        auto bad = resolve_profile(base_doc, ev_bad);
        CHECK(!bad.ok);
        EXPECT_ERR(bad.error, Status::NoDataTypeMismatch, "NODATA:type-mismatch:CYBER_LLAMA_DEV_MODE");

        ResolveInputs ev_explicit;
        ev_explicit.env["CYBER_LLAMA_ALLOW_SLEEP_WINDOW"] = "on";
        const ResolvedProfile exp = RESOLVE_OK(base_doc, ev_explicit);
        CHECK_EQ(exp.settings.quiet_hours_policy, std::string("override"));
        CHECK_EQ(evaluate_quiet_hours(exp, 23).token, std::string("OK:sleep-window-override"));

        ResolveInputs both;
        both.env["CYBER_LLAMA_DEV_MODE"] = "1";
        both.env["CYBER_LLAMA_ALLOW_SLEEP_WINDOW"] = "1";
        auto conflict = resolve_profile(base_doc, both);
        CHECK(!conflict.ok);
        EXPECT_ERR(conflict.error, Status::NoDataConflict, "NODATA:conflict:env-quiet-policy");
    }
    // Explicit request outranks env: can keep fail_closed or select override.
    {
        ResolveInputs in;
        in.env["CYBER_LLAMA_DEV_MODE"] = "1";
        in.request_patch["scheduler.quiet_hours_policy"] = make_string("fail_closed");
        const ResolvedProfile fp = RESOLVE_OK(base_doc, in);
        CHECK_EQ(fp.settings.quiet_hours_policy, std::string("fail_closed"));
        CHECK_EQ(prov_layer(fp, "scheduler.quiet_hours_policy"), "request");
        CHECK(!evaluate_quiet_hours(fp, 23).allowed);

        in.request_patch["scheduler.quiet_hours_policy"] = make_string("override");
        const ResolvedProfile op = RESOLVE_OK(base_doc, in);
        CHECK_EQ(evaluate_quiet_hours(op, 23).token, std::string("OK:sleep-window-override"));
        CHECK(verify_profile(op));
    }
    // Legacy sleep hour env parsing is strict: out-of-range / non-int are
    // negative, never silent defaults.
    {
        ResolveInputs in;
        in.env["CYBER_LLAMA_SLEEP_START"] = "99";
        auto o = resolve_profile(base_doc, in);
        CHECK(!o.ok);
        EXPECT_ERR(o.error, Status::NoDataOutOfRange,
                   "NODATA:out-of-range:scheduler.quiet_start_hour");

        ResolveInputs in2;
        in2.env["CYBER_LLAMA_SLEEP_START"] = "abc";
        auto o2 = resolve_profile(base_doc, in2);
        CHECK(!o2.ok);
        EXPECT_ERR(o2.error, Status::NoDataTypeMismatch,
                   "NODATA:type-mismatch:scheduler.quiet_start_hour");

        ResolveInputs in3;
        in3.env["CYBER_LLAMA_SLEEP_START"] = "23";
        in3.env["CYBER_LLAMA_SLEEP_END"] = "6";
        const ResolvedProfile p3 = RESOLVE_OK(base_doc, in3);
        CHECK_EQ(p3.settings.quiet_start_hour, 23);
        CHECK_EQ(p3.settings.quiet_end_hour, 6);
        CHECK_EQ(prov_source(p3, "scheduler.quiet_start_hour"),
                 std::string("legacy-env:CYBER_LLAMA_SLEEP_START"));
        CHECK(evaluate_quiet_hours(p3, 23).in_quiet_window);
        CHECK(evaluate_quiet_hours(p3, 6).allowed);
    }
    // Persisted profiles cannot enable override or dev mode.
    {
        auto o1 = resolve_profile(
                PARSE_OK(R"({"schema_version":1,"settings":{"scheduler.quiet_hours_policy":"override"}})"),
                ResolveInputs{});
        CHECK(!o1.ok);
        EXPECT_ERR(o1.error, Status::RedQuietPolicyLayer,
                   "RED:quiet-policy-requires-explicit-layer");
        auto o2 = resolve_profile(
                PARSE_OK(R"({"schema_version":1,"settings":{"scheduler.quiet_hours_policy":"dev_mode"}})"),
                ResolveInputs{});
        CHECK(!o2.ok);
        EXPECT_ERR(o2.error, Status::RedQuietPolicyLayer,
                   "RED:quiet-policy-requires-explicit-layer");
        auto o3 = resolve_profile(
                PARSE_OK(R"json({"schema_version":1,"profile":"sneaky","profiles":{"sneaky":{"scheduler.quiet_hours_policy":"dev_mode"}}})json"),
                ResolveInputs{});
        CHECK(!o3.ok);
        EXPECT_ERR(o3.error, Status::RedQuietPolicyLayer,
                   "RED:quiet-policy-requires-explicit-layer");
        // Explicit request can still override the persisted policy back to safe.
        ResolveInputs safe_req;
        safe_req.request_patch["scheduler.quiet_hours_policy"] = make_string("fail_closed");
        const ResolvedProfile safe = RESOLVE_OK(
                PARSE_OK(R"({"schema_version":1,"settings":{"scheduler.quiet_hours_policy":"override"}})"),
                safe_req);
        CHECK_EQ(safe.settings.quiet_hours_policy, std::string("fail_closed"));
        CHECK(verify_profile(safe));
    }
}

// ---------------------------------------------------------------------------
// 8. Merge / diff / partial rollback / ProfileStore history
// ---------------------------------------------------------------------------

void test_merge_diff_rollback_store() {
    const Document base_doc = PARSE_OK(R"({"schema_version":1})");
    const ResolvedProfile base = RESOLVE_OK(base_doc, ResolveInputs{});

    Patch p1;
    p1["inference.threads_decode"] = make_int(16);
    p1["inference.n_ctx"] = make_int(4096);
    auto a1 = apply_patch(base, Layer::Request, "request", p1);
    CHECK(a1.ok);
    if (!a1.ok) {
        return;
    }
    const ResolvedProfile pr1 = a1.value;
    CHECK_EQ(pr1.settings.threads_decode, 16);
    CHECK_EQ(pr1.settings.n_ctx, 4096);
    CHECK_EQ(prov_source(pr1, "inference.threads_decode"), std::string("request"));
    CHECK(verify_profile(pr1));

    const std::vector<ProfileChange> d1 = diff_profiles(base, pr1);
    CHECK_EQ(d1.size(), 2u);
    CHECK(has_change(d1, "inference.n_ctx", make_int(8192), make_int(4096)));
    CHECK(has_change(d1, "inference.threads_decode", make_int(8), make_int(16)));
    for (const auto & c : d1) {
        CHECK_EQ(c.before_layer, std::string("default"));
        CHECK_EQ(c.after_layer, std::string("request"));
        CHECK_EQ(c.before_source, std::string("code-default"));
        CHECK_EQ(c.after_source, std::string("request"));
    }

    // Lower-precedence merge cannot override Request provenance.
    Patch p_low;
    p_low["inference.threads_decode"] = make_int(4);
    auto low = apply_patch(pr1, Layer::File, "file-settings", p_low);
    CHECK(low.ok);
    if (low.ok) {
        CHECK_EQ(low.value.settings.threads_decode, 16);
        CHECK_EQ(prov_layer(low.value, "inference.threads_decode"), "request");
        CHECK(diff_profiles(pr1, low.value).empty());
        CHECK(verify_profile(low.value));
    }

    // Equal layer overrides and updates provenance.
    auto eq = apply_patch(pr1, Layer::Request, "request-2", p_low);
    CHECK(eq.ok);
    ResolvedProfile pr_eq;
    if (eq.ok) {
        pr_eq = eq.value;
        CHECK_EQ(pr_eq.settings.threads_decode, 4);
        CHECK_EQ(prov_source(pr_eq, "inference.threads_decode"), std::string("request-2"));
        const auto deq = diff_profiles(pr1, pr_eq);
        CHECK_EQ(deq.size(), 1u);
        CHECK(has_change(deq, "inference.threads_decode", make_int(16), make_int(4)));
        CHECK(verify_profile(pr_eq));
    }

    // Higher layer overrides and changes provenance (base is Default here).
    Patch p_env;
    p_env["inference.threads_decode"] = make_int(2);
    auto hi = apply_patch(base, Layer::Env, "env:VAR", p_env);
    CHECK(hi.ok);
    if (hi.ok) {
        CHECK_EQ(hi.value.settings.threads_decode, 2);
        CHECK_EQ(prov_layer(hi.value, "inference.threads_decode"), "env");
        CHECK(verify_profile(hi.value));
    }
    // Env is lower than Request, so it cannot override pr1.
    auto lower_env = apply_patch(pr1, Layer::Env, "env:VAR", p_env);
    CHECK(lower_env.ok);
    if (lower_env.ok) {
        CHECK_EQ(lower_env.value.settings.threads_decode, 16);
        CHECK_EQ(prov_layer(lower_env.value, "inference.threads_decode"), "request");
        CHECK(verify_profile(lower_env.value));
    }

    // Atomic failure: one valid key + one conflicting key leaves no partial output.
    {
        Patch bad;
        bad["inference.threads_decode"] = make_int(4);
        bad["context.reserve_tokens"] = make_int(4096); // >= n_ctx=4096 conflict
        auto o = apply_patch(pr1, Layer::Request, "request", bad);
        CHECK(!o.ok);
        EXPECT_ERR(o.error, Status::NoDataConflict, "NODATA:conflict:context-reserve-vs-ctx");
        CHECK_EQ(pr1.settings.threads_decode, 16);
        CHECK_EQ(pr1.settings.context_reserve_tokens, 512);
        CHECK(verify_profile(pr1));
    }

    // Partial rollback of selected keys only, preserving others.
    {
        Patch p2;
        p2["inference.threads_decode"] = make_int(32);
        p2["inference.top_p"] = make_double(0.8);
        auto a2 = apply_patch(pr1, Layer::Request, "request", p2);
        CHECK(a2.ok);
        if (!a2.ok) {
            return;
        }
        const ResolvedProfile cur = a2.value;
        const std::vector<std::string> keys = {"inference.threads_decode"};
        auto rb = rollback_keys(cur, pr1, keys);
        CHECK(rb.ok);
        if (rb.ok) {
            CHECK_EQ(rb.value.settings.threads_decode, 16);
            CHECK_EQ(rb.value.settings.n_ctx, 4096);
            CHECK(std::fabs(rb.value.settings.top_p - 0.8) < 1.0e-12);
            CHECK_EQ(prov_source(rb.value, "inference.threads_decode"), std::string("request"));
            CHECK(verify_profile(rb.value));
        }
        auto empty = rollback_keys(cur, pr1, {});
        CHECK(empty.ok);
        if (empty.ok) {
            CHECK_EQ(empty.value.receipt_sha256, cur.receipt_sha256);
        }
        auto bad_key = rollback_keys(cur, pr1, {"scheduler.nope"});
        CHECK(!bad_key.ok);
        EXPECT_ERR(bad_key.error, Status::NoDataUnknownKey, "NODATA:unknown-key:scheduler.nope");

        // Snapshot key causing a conflict with current makes rollback atomic.
        const ResolvedProfile snap_ctx = RESOLVE_OK(
                base_doc, [] {
                    ResolveInputs in;
                    in.request_patch["inference.n_ctx"] = make_int(256);
                    in.request_patch["context.reserve_tokens"] = make_int(0);
                    return in;
                }());
        auto conf = rollback_keys(cur, snap_ctx, {"inference.n_ctx"});
        CHECK(!conf.ok);
        EXPECT_ERR(conf.error, Status::NoDataConflict, "NODATA:conflict:context-reserve-vs-ctx");
        CHECK_EQ(cur.settings.n_ctx, 4096);
    }

    // ProfileStore lifecycle, precedence-aware apply, history and rollback.
    {
        ProfileStore store;
        auto no_cur = store.apply(Layer::Request, "request", Patch{});
        CHECK(!no_cur.ok());
        EXPECT_ERR(no_cur, Status::NoDataNoProfile, "NODATA:no-profile");
        auto no_rb = store.rollback(1);
        CHECK(!no_rb.ok());
        EXPECT_ERR(no_rb, Status::NoDataRollbackUnavailable, "NODATA:rollback-unavailable");

        Error le = store.load_json(
                R"({"schema_version":1,"settings":{"inference.threads_decode":4}})");
        CHECK(le.ok());
        Error re = store.resolve(ResolveInputs{});
        CHECK(re.ok());
        CHECK(store.has_current());
        CHECK_EQ(store.current().settings.threads_decode, 4);
        CHECK_EQ(store.history_size(), 0u);

        store.set_env({{"CYBER_LLAMA_PROFILE_INFERENCE_THREADS_DECODE", "6"}});
        Error re2 = store.resolve(ResolveInputs{});
        CHECK(re2.ok());
        CHECK_EQ(store.current().settings.threads_decode, 6);
        CHECK_EQ(static_cast<int>(store.current().provenance.at("inference.threads_decode").layer),
                 static_cast<int>(Layer::Env));

        Patch req1;
        req1["inference.threads_decode"] = make_int(8);
        CHECK(store.apply(Layer::Request, "request", req1).ok());
        CHECK_EQ(store.history_size(), 1u);
        CHECK_EQ(store.current().settings.threads_decode, 8);
        const auto last_diff = store.diff_from_previous();
        CHECK_EQ(last_diff.size(), 1u);
        CHECK(has_change(last_diff, "inference.threads_decode", make_int(6), make_int(8)));

        Patch req2;
        req2["inference.n_ctx"] = make_int(4096);
        CHECK(store.apply(Layer::Request, "request", req2).ok());
        CHECK_EQ(store.history_size(), 2u);
        CHECK_EQ(store.current().settings.n_ctx, 4096);

        // Failed apply pushes no history and does not mutate current.
        const std::string before_fail = store.current().receipt_sha256;
        Patch bad_job;
        bad_job["inference.n_ctx"] = make_int(512);
        bad_job["context.reserve_tokens"] = make_int(512);
        auto fail_apply = store.apply(Layer::Request, "request", bad_job);
        CHECK(!fail_apply.ok());
        EXPECT_ERR(fail_apply, Status::NoDataConflict, "NODATA:conflict:context-reserve-vs-ctx");
        CHECK_EQ(store.history_size(), 2u);
        CHECK_EQ(store.current().receipt_sha256, before_fail);
        CHECK_EQ(store.current().settings.n_ctx, 4096);

        // Failed resolve leaves current/history intact.
        ResolveInputs bad_resolve;
        bad_resolve.request_patch["inference.n_ctx"] = make_string("bad");
        Error br = store.resolve(bad_resolve);
        CHECK(!br.ok());
        EXPECT_ERR(br, Status::NoDataTypeMismatch, "NODATA:type-mismatch:inference.n_ctx");
        CHECK(store.has_current());
        CHECK_EQ(store.current().receipt_sha256, before_fail);
        CHECK_EQ(store.history_size(), 2u);

        // Rollback one and then two steps; extra rollback fails typed.
        Error rb1 = store.rollback(1);
        CHECK(rb1.ok());
        CHECK_EQ(store.current().settings.n_ctx, 8192);
        CHECK_EQ(store.current().settings.threads_decode, 8);
        CHECK_EQ(store.history_size(), 1u);
        Error rb2 = store.rollback(1);
        CHECK(rb2.ok());
        CHECK_EQ(store.current().settings.threads_decode, 6);
        CHECK_EQ(store.history_size(), 0u);
        CHECK(verify_profile(store.current()));
        Error rb3 = store.rollback(1);
        CHECK(!rb3.ok());
        EXPECT_ERR(rb3, Status::NoDataRollbackUnavailable, "NODATA:rollback-unavailable");

        // load_json failure leaves document and current unchanged.
        Error bad_load = store.load_json(R"({"schema_version":1,"settings":)");
        CHECK(!bad_load.ok());
        EXPECT_ERR(bad_load, Status::NoDataTruncated, "NODATA:truncated");
        CHECK(store.has_current());
        CHECK_EQ(store.current().settings.threads_decode, 6);
    }
}

// ---------------------------------------------------------------------------
// 9. KV compression policy settings (R269, additive)
// ---------------------------------------------------------------------------

void test_kv_compression_policy() {
    const std::string manifest = schema_manifest_json();
    CHECK(manifest.find("\"key\":\"kv.codec\"") != std::string::npos);
    CHECK(manifest.find("\"key\":\"kv.bits\"") != std::string::npos);
    CHECK(manifest.find("\"key\":\"kv.rank\"") != std::string::npos);
    CHECK(manifest.find("\"key\":\"kv.block\"") != std::string::npos);
    CHECK(manifest.find("\"key\":\"kv.qjl\"") != std::string::npos);
    CHECK(manifest.find("\"key\":\"kv.qjl_projections\"") != std::string::npos);
    CHECK(manifest.find("\"key\":\"kv.error_budget\"") != std::string::npos);
    CHECK(manifest.find("\"key\":\"kv.fallback\"") != std::string::npos);
    CHECK(manifest.find("\"key\":\"kv.salience\"") != std::string::npos);
    CHECK(manifest.find("\"key\":\"kv.pinned\"") != std::string::npos);
    CHECK(is_known_setting_key("kv.codec"));
    CHECK(is_known_setting_key("kv.error_budget"));
    CHECK(kv_codec_is_lossless("lossless"));
    CHECK(kv_codec_is_lossless("ckv2"));
    CHECK(kv_codec_is_lossy("mps"));
    CHECK(kv_codec_is_lossy("kvec"));
    CHECK(kv_codec_is_lossy("kvql"));
    CHECK(kv_codec_is_lossy("astr"));
    CHECK(kv_codec_is_lossy("shard"));
    CHECK(kv_codec_is_lossy("composed"));
    CHECK(kv_codec_is_lossy("kv-rot-entropy"));
    CHECK(kv_codec_is_lossy("kv-mixed-precision"));
    CHECK(!kv_codec_is_lossless("mps"));
    CHECK(!kv_codec_is_lossy("ckv2"));
    CHECK(!kv_codec_is_lossless("bogus"));
    CHECK(!kv_codec_is_lossy("bogus"));
    CHECK_EQ(env_var_for_key("kv.codec"),
             std::string("CYBER_LLAMA_PROFILE_KV_CODEC"));
    CHECK_EQ(env_var_for_key("kv.error_budget"),
             std::string("CYBER_LLAMA_PROFILE_KV_ERROR_BUDGET"));

    // Defaults preserve lossless CKV2 and safe pinned/quiet policy.
    {
        const Document doc = PARSE_OK(R"({"schema_version":1})");
        const ResolvedProfile p = RESOLVE_OK(doc, ResolveInputs{});
        CHECK_EQ(p.settings.kv_codec, std::string("ckv2"));
        CHECK_EQ(p.settings.kv_bits, 0);
        CHECK_EQ(p.settings.kv_rank, 0);
        CHECK_EQ(p.settings.kv_block, 0);
        CHECK(!p.settings.kv_qjl);
        CHECK_EQ(p.settings.kv_qjl_projections, 0);
        CHECK(std::fabs(p.settings.kv_error_budget) < 1.0e-12);
        CHECK(!p.settings.kv_fallback);
        CHECK_EQ(p.settings.kv_salience, std::string("off"));
        CHECK(p.settings.kv_pinned);
        CHECK(prov_layer(p, "kv.codec") == "default");
        CHECK(p.canonical_json.find("\"kv.codec\":\"ckv2\"") != std::string::npos);
        CHECK(verify_profile(p));
    }

    // Every codec/policy name resolves with its required bounds.
    {
        const Document doc = PARSE_OK(R"({"schema_version":1,"settings":{"kv.codec":"lossless"}})");
        CHECK(RESOLVE_OK(doc, ResolveInputs{}).settings.kv_codec == "lossless");

        const Document mps = PARSE_OK(R"({"schema_version":1,"settings":{
            "kv.codec":"mps","kv.rank":8,"kv.error_budget":0.05}})");
        const ResolvedProfile pm = RESOLVE_OK(mps, ResolveInputs{});
        CHECK_EQ(pm.settings.kv_codec, std::string("mps"));
        CHECK_EQ(pm.settings.kv_rank, 8);
        CHECK(verify_profile(pm));

        const Document kvec = PARSE_OK(R"({"schema_version":1,"settings":{
            "kv.codec":"kvec","kv.bits":8,"kv.block":32,"kv.error_budget":0.05}})");
        const ResolvedProfile pk = RESOLVE_OK(kvec, ResolveInputs{});
        CHECK_EQ(pk.settings.kv_bits, 8);
        CHECK_EQ(pk.settings.kv_block, 32);
        CHECK(verify_profile(pk));

        const Document kvql = PARSE_OK(R"({"schema_version":1,"settings":{
            "kv.codec":"kvql","kv.bits":4,"kv.block":32,"kv.error_budget":0.05}})");
        CHECK(verify_profile(RESOLVE_OK(kvql, ResolveInputs{})));

        const Document astr = PARSE_OK(R"({"schema_version":1,"settings":{
            "kv.codec":"astr","kv.bits":8,"kv.rank":16,"kv.block":32,
            "kv.error_budget":0.05,"kv.salience":"uniform","kv.fallback":true}})");
        const ResolvedProfile pa = RESOLVE_OK(astr, ResolveInputs{});
        CHECK_EQ(pa.settings.kv_salience, std::string("uniform"));
        CHECK(pa.settings.kv_fallback);
        CHECK(verify_profile(pa));

        const Document shard = PARSE_OK(R"({"schema_version":1,"settings":{
            "kv.codec":"shard","kv.bits":4,"kv.rank":8,"kv.block":32,
            "kv.qjl":true,"kv.qjl_projections":16,"kv.error_budget":0.05,
            "kv.salience":"uniform"}})");
        const ResolvedProfile ps = RESOLVE_OK(shard, ResolveInputs{});
        CHECK_EQ(ps.settings.kv_qjl_projections, 16);
        CHECK(verify_profile(ps));

        const Document composed = PARSE_OK(R"({"schema_version":1,"settings":{
            "kv.codec":"composed","kv.bits":8,"kv.rank":8,"kv.block":32,
            "kv.error_budget":0.05,"kv.fallback":true}})");
        CHECK(verify_profile(RESOLVE_OK(composed, ResolveInputs{})));

        const Document kvrot = PARSE_OK(R"({"schema_version":1,"settings":{
            "kv.codec":"kv-rot-entropy","kv.bits":8,"kv.block":32,
            "kv.error_budget":0.05,"kv.fallback":true}})");
        const ResolvedProfile pr = RESOLVE_OK(kvrot, ResolveInputs{});
        CHECK_EQ(pr.settings.kv_codec, std::string("kv-rot-entropy"));
        CHECK_EQ(pr.settings.kv_bits, 8);
        CHECK_EQ(pr.settings.kv_block, 32);
        CHECK(pr.settings.kv_fallback);
        CHECK(verify_profile(pr));

        const Document kvmp = PARSE_OK(R"({"schema_version":1,"settings":{
            "kv.codec":"kv-mixed-precision","kv.block":64,
            "kv.error_budget":0.05}})");
        const ResolvedProfile pmp = RESOLVE_OK(kvmp, ResolveInputs{});
        CHECK_EQ(pmp.settings.kv_codec, std::string("kv-mixed-precision"));
        CHECK_EQ(pmp.settings.kv_bits, 0);
        CHECK_EQ(pmp.settings.kv_rank, 0);
        CHECK_EQ(pmp.settings.kv_block, 64);
        CHECK(verify_profile(pmp));
    }

    // Precedence: named profile < file settings < model override < env < request.
    {
        const Document doc = PARSE_OK(R"({
            "schema_version":1,
            "profile":"kv-profile",
            "profiles":{"kv-profile":{
                "kv.codec":"mps","kv.rank":8,"kv.error_budget":0.05}},
            "settings":{"kv.rank":4},
            "model_overrides":{"m": {"kv.block":0}}
        })");
        ResolveInputs in;
        in.model = "m";
        const ResolvedProfile p1 = RESOLVE_OK(doc, in);
        CHECK_EQ(p1.settings.kv_codec, std::string("mps"));
        CHECK_EQ(p1.settings.kv_rank, 4);
        CHECK(prov_layer(p1, "kv.codec") == "named-profile");
        CHECK(prov_source(p1, "kv.codec") == "builtin-profile:kv-profile" ||
              prov_source(p1, "kv.codec") == "profile:kv-profile" ||
              prov_source(p1, "kv.codec").find("kv-profile") != std::string::npos);
        CHECK(prov_layer(p1, "kv.rank") == "file" ||
              prov_layer(p1, "kv.rank") == "named-profile");
        CHECK(verify_profile(p1));

        ResolveInputs env_in;
        env_in.model = "m";
        env_in.env["CYBER_LLAMA_PROFILE_KV_CODEC"] = "shard";
        env_in.env["CYBER_LLAMA_PROFILE_KV_BITS"] = "4";
        env_in.env["CYBER_LLAMA_PROFILE_KV_BLOCK"] = "32";
        env_in.env["CYBER_LLAMA_PROFILE_KV_QJL"] = "on";
        env_in.env["CYBER_LLAMA_PROFILE_KV_QJL_PROJECTIONS"] = "12";
        env_in.env["CYBER_LLAMA_PROFILE_KV_SALIENCE"] = "uniform";
        env_in.env["CYBER_LLAMA_PROFILE_KV_ERROR_BUDGET"] = "0.04";
        env_in.request_patch["kv.rank"] = make_int(6);
        const ResolvedProfile p2 = RESOLVE_OK(doc, env_in);
        CHECK_EQ(p2.settings.kv_codec, std::string("shard"));
        CHECK_EQ(p2.settings.kv_rank, 6);
        CHECK_EQ(p2.settings.kv_bits, 4);
        CHECK(p2.settings.kv_qjl);
        CHECK_EQ(p2.settings.kv_qjl_projections, 12);
        CHECK_EQ(p2.settings.kv_salience, std::string("uniform"));
        CHECK(std::fabs(p2.settings.kv_error_budget - 0.04) < 1.0e-12);
        CHECK(prov_layer(p2, "kv.codec") == "env");
        CHECK(prov_layer(p2, "kv.rank") == "request");
        CHECK(prov_source(p2, "kv.codec") == "env:CYBER_LLAMA_PROFILE_KV_CODEC");
        CHECK(verify_profile(p2));
    }

    // New R284 arms also resolve through env/profile/request precedence.
    {
        const Document doc = PARSE_OK(R"({"schema_version":1})");
        ResolveInputs in;
        in.env["CYBER_LLAMA_PROFILE_KV_CODEC"] = "kv-mixed-precision";
        in.env["CYBER_LLAMA_PROFILE_KV_BLOCK"] = "64";
        in.env["CYBER_LLAMA_PROFILE_KV_ERROR_BUDGET"] = "0.03";
        const ResolvedProfile p1 = RESOLVE_OK(doc, in);
        CHECK_EQ(p1.settings.kv_codec, std::string("kv-mixed-precision"));
        CHECK_EQ(p1.settings.kv_block, 64);
        CHECK(prov_layer(p1, "kv.codec") == "env");
        CHECK(verify_profile(p1));

        // Explicit request codec override keeps the valid env bounds.
        in.env["CYBER_LLAMA_PROFILE_KV_BITS"] = "8";
        in.request_patch["kv.codec"] = make_string("kv-rot-entropy");
        const ResolvedProfile p2 = RESOLVE_OK(doc, in);
        CHECK_EQ(p2.settings.kv_codec, std::string("kv-rot-entropy"));
        CHECK_EQ(p2.settings.kv_bits, 8);
        CHECK_EQ(p2.settings.kv_block, 64);
        CHECK(prov_layer(p2, "kv.codec") == "request");
        CHECK(prov_layer(p2, "kv.bits") == "env");
        CHECK(verify_profile(p2));
    }

    // Bounds / types / invalid enum / secret rejection.
    {
        auto reject = [](const char * json, Status st, const std::string & tok) {
            auto parsed = parse_document_json(json);
            ++g_checks;
            if (!parsed.ok) {
                expect_error_at(__LINE__, parsed.error, st, tok);
                return;
            }
            auto o = resolve_profile(parsed.value, ResolveInputs{});
            if (o.ok) {
                fail_line(__LINE__, std::string("expected reject ") + tok);
                return;
            }
            expect_error_at(__LINE__, o.error, st, tok);
        };
        reject(R"({"schema_version":1,"settings":{"kv.bits":17}})",
               Status::NoDataOutOfRange, "NODATA:out-of-range:kv.bits");
        reject(R"({"schema_version":1,"settings":{"kv.rank":1025}})",
               Status::NoDataOutOfRange, "NODATA:out-of-range:kv.rank");
        reject(R"({"schema_version":1,"settings":{"kv.block":4097}})",
               Status::NoDataOutOfRange, "NODATA:out-of-range:kv.block");
        reject(R"({"schema_version":1,"settings":{"kv.qjl_projections":257}})",
               Status::NoDataOutOfRange, "NODATA:out-of-range:kv.qjl_projections");
        reject(R"({"schema_version":1,"settings":{"kv.error_budget":0.3}})",
               Status::NoDataOutOfRange, "NODATA:out-of-range:kv.error_budget");
        reject(R"({"schema_version":1,"settings":{"kv.bits":true}})",
               Status::NoDataTypeMismatch, "NODATA:type-mismatch:kv.bits");
        reject(R"({"schema_version":1,"settings":{"kv.codec":"zstd"}})",
               Status::NoDataInvalidEnum, "NODATA:invalid-enum:kv.codec");
        reject(R"({"schema_version":1,"settings":{"kv.codec":"x api_key=abc"}})",
               Status::RedSecretRejected, "RED:secret-rejected:kv.codec");
        reject(R"({"schema_version":1,"settings":{"kv.api_key":"x"}})",
               Status::RedSecretRejected, "RED:secret-rejected:kv.api_key");

        Document envdoc = PARSE_OK(R"({"schema_version":1})");
        ResolveInputs ei;
        ei.env["CYBER_LLAMA_PROFILE_KV_BITS"] = "abc";
        auto eo = resolve_profile(envdoc, ei);
        CHECK(!eo.ok);
        EXPECT_ERR(eo.error, Status::NoDataTypeMismatch, "NODATA:type-mismatch:kv.bits");
        ei.env.clear();
        ei.env["CYBER_LLAMA_PROFILE_KV_API_KEY"] = "sk-live-secret";
        auto eo2 = resolve_profile(envdoc, ei);
        CHECK(!eo2.ok);
        EXPECT_ERR(eo2.error, Status::RedSecretRejected, "RED:secret-rejected");
        ei.env.clear();
        ei.env["CYBER_LLAMA_PROFILE_KV_CODEC"] = "x api_key=abc";
        auto eo3 = resolve_profile(envdoc, ei);
        CHECK(!eo3.ok);
        EXPECT_ERR(eo3.error, Status::RedSecretRejected, "RED:secret-rejected:kv.codec");
    }

    // Cross-field conflicts and codec-specific bounds.
    {
        auto reject_conflict = [](const char * json, Status st, const std::string & tok) {
            const Document d = PARSE_OK(json);
            auto o = resolve_profile(d, ResolveInputs{});
            ++g_checks;
            if (o.ok) {
                fail_line(__LINE__, std::string("expected conflict ") + tok);
                return;
            }
            expect_error_at(__LINE__, o.error, st, tok);
        };
        reject_conflict(R"({"schema_version":1,"settings":{"kv.codec":"ckv2","kv.bits":8}})",
                        Status::NoDataConflict, "NODATA:conflict:kv-lossless-fields");
        reject_conflict(R"({"schema_version":1,"settings":{"kv.codec":"lossless","kv.fallback":true}})",
                        Status::NoDataConflict, "NODATA:conflict:kv-lossless-fields");
        reject_conflict(R"({"schema_version":1,"settings":{"kv.codec":"mps","kv.rank":8,"kv.error_budget":0.05,"kv.bits":4}})",
                        Status::NoDataConflict, "NODATA:conflict:kv-mps-fields");
        reject_conflict(R"({"schema_version":1,"settings":{"kv.codec":"mps","kv.rank":0,"kv.error_budget":0.05}})",
                        Status::NoDataOutOfRange, "NODATA:out-of-range:kv.rank");
        reject_conflict(R"({"schema_version":1,"settings":{"kv.codec":"mps","kv.rank":8,"kv.error_budget":0}})",
                        Status::NoDataConflict, "NODATA:conflict:kv-error-budget");
        reject_conflict(R"({"schema_version":1,"settings":{"kv.codec":"mps","kv.rank":8,"kv.error_budget":0.05,"kv.pinned":false}})",
                        Status::RedUnsafeOption, "RED:unsafe-option:kv-pinned-lossy");
        reject_conflict(R"({"schema_version":1,"settings":{"kv.codec":"mps","kv.rank":8,"kv.error_budget":0.05,"kv.salience":"uniform"}})",
                        Status::NoDataConflict, "NODATA:conflict:kv-salience-codec");
        reject_conflict(R"({"schema_version":1,"settings":{"kv.codec":"kvec","kv.bits":1,"kv.block":32,"kv.error_budget":0.05}})",
                        Status::NoDataOutOfRange, "NODATA:out-of-range:kv.bits");
        reject_conflict(R"({"schema_version":1,"settings":{"kv.codec":"kvec","kv.bits":8,"kv.block":0,"kv.error_budget":0.05}})",
                        Status::NoDataOutOfRange, "NODATA:out-of-range:kv.block");
        reject_conflict(R"({"schema_version":1,"settings":{"kv.codec":"kvec","kv.bits":8,"kv.block":32,"kv.error_budget":0.05,"kv.rank":4}})",
                        Status::NoDataConflict, "NODATA:conflict:kv-kvec-fields");
        reject_conflict(R"({"schema_version":1,"settings":{"kv.codec":"kvql","kv.bits":8,"kv.block":24,"kv.error_budget":0.05}})",
                        Status::NoDataConflict, "NODATA:conflict:kv-kvql-block-pow2");
        reject_conflict(R"({"schema_version":1,"settings":{"kv.codec":"astr","kv.bits":10,"kv.rank":16,"kv.error_budget":0.05}})",
                        Status::NoDataOutOfRange, "NODATA:out-of-range:kv.bits");
        reject_conflict(R"({"schema_version":1,"settings":{"kv.codec":"astr","kv.bits":8,"kv.rank":65,"kv.error_budget":0.05}})",
                        Status::NoDataOutOfRange, "NODATA:out-of-range:kv.rank");
        reject_conflict(R"({"schema_version":1,"settings":{"kv.codec":"astr","kv.bits":8,"kv.rank":16,"kv.block":24,"kv.error_budget":0.05}})",
                        Status::NoDataOutOfRange, "NODATA:out-of-range:kv.block");
        reject_conflict(R"({"schema_version":1,"settings":{"kv.codec":"shard","kv.bits":4,"kv.rank":8,"kv.block":32,"kv.error_budget":0.05,"kv.qjl":true,"kv.qjl_projections":0}})",
                        Status::NoDataConflict, "NODATA:conflict:kv-qjl-projections");
        reject_conflict(R"({"schema_version":1,"settings":{"kv.codec":"shard","kv.bits":4,"kv.rank":8,"kv.block":32,"kv.error_budget":0.05,"kv.qjl":false,"kv.qjl_projections":16}})",
                        Status::NoDataConflict, "NODATA:conflict:kv-qjl-projections");
        reject_conflict(R"({"schema_version":1,"settings":{"kv.codec":"shard","kv.bits":4,"kv.rank":8,"kv.block":32,"kv.error_budget":0.05,"kv.qjl":true,"kv.qjl_projections":16,"kv.pinned":false}})",
                        Status::RedUnsafeOption, "RED:unsafe-option:kv-pinned-lossy");
        reject_conflict(R"({"schema_version":1,"settings":{"kv.codec":"mps","kv.rank":8,"kv.error_budget":0.05,"kv.qjl":true,"kv.qjl_projections":8}})",
                        Status::NoDataConflict, "NODATA:conflict:kv-qjl-codec");
        reject_conflict(R"({"schema_version":1,"settings":{"kv.codec":"kv-rot-entropy","kv.bits":9,"kv.block":32,"kv.error_budget":0.05}})",
                        Status::NoDataOutOfRange, "NODATA:out-of-range:kv.bits");
        reject_conflict(R"({"schema_version":1,"settings":{"kv.codec":"kv-rot-entropy","kv.bits":8,"kv.block":24,"kv.error_budget":0.05}})",
                        Status::NoDataConflict, "NODATA:conflict:kv-kvrot-block-pow2");
        reject_conflict(R"({"schema_version":1,"settings":{"kv.codec":"kv-rot-entropy","kv.bits":8,"kv.block":1,"kv.error_budget":0.05}})",
                        Status::NoDataOutOfRange, "NODATA:out-of-range:kv.block");
        reject_conflict(R"({"schema_version":1,"settings":{"kv.codec":"kv-rot-entropy","kv.bits":8,"kv.block":32,"kv.error_budget":0.05,"kv.rank":4}})",
                        Status::NoDataConflict, "NODATA:conflict:kv-kvrot-fields");
        reject_conflict(R"({"schema_version":1,"settings":{"kv.codec":"kv-rot-entropy","kv.bits":8,"kv.block":32,"kv.error_budget":0.05,"kv.salience":"uniform"}})",
                        Status::NoDataConflict, "NODATA:conflict:kv-salience-codec");
        reject_conflict(R"({"schema_version":1,"settings":{"kv.codec":"kv-mixed-precision","kv.bits":8,"kv.block":64,"kv.error_budget":0.05}})",
                        Status::NoDataConflict, "NODATA:conflict:kv-kvmp-fields");
        reject_conflict(R"({"schema_version":1,"settings":{"kv.codec":"kv-mixed-precision","kv.block":7,"kv.error_budget":0.05}})",
                        Status::NoDataOutOfRange, "NODATA:out-of-range:kv.block");
        reject_conflict(R"({"schema_version":1,"settings":{"kv.codec":"kv-mixed-precision","kv.block":48,"kv.error_budget":0.05}})",
                        Status::NoDataConflict, "NODATA:conflict:kv-kvmp-block-pow2");
        reject_conflict(R"({"schema_version":1,"settings":{"kv.codec":"kv-mixed-precision","kv.block":64,"kv.error_budget":0.05,"kv.rank":4}})",
                        Status::NoDataConflict, "NODATA:conflict:kv-kvmp-fields");
        reject_conflict(R"({"schema_version":1,"settings":{"kv.codec":"kv-mixed-precision","kv.block":64,"kv.error_budget":0.05,"kv.pinned":false}})",
                        Status::RedUnsafeOption, "RED:unsafe-option:kv-pinned-lossy");

        // Lossy codecs fail closed under non-fail_closed quiet policy layers.
        const Document lossy = PARSE_OK(R"({"schema_version":1,"settings":{
            "kv.codec":"mps","kv.rank":8,"kv.error_budget":0.05}})");
        ResolveInputs dev;
        dev.env["CYBER_LLAMA_DEV_MODE"] = "1";
        auto dro = resolve_profile(lossy, dev);
        CHECK(!dro.ok);
        EXPECT_ERR(dro.error, Status::NoDataConflict,
                   "NODATA:conflict:lossy-kv-quiet-policy");
        ResolveInputs req;
        req.request_patch["scheduler.quiet_hours_policy"] = make_string("override");
        auto rro = resolve_profile(lossy, req);
        CHECK(!rro.ok);
        EXPECT_ERR(rro.error, Status::NoDataConflict,
                   "NODATA:conflict:lossy-kv-quiet-policy");
        // Lossless KV remains compatible with an explicit env override layer.
        const Document lossless = PARSE_OK(R"({"schema_version":1,"settings":{
            "kv.codec":"ckv2"}})");
        auto lro = resolve_profile(lossless, dev);
        CHECK(lro.ok);
        if (lro.ok) {
            CHECK_EQ(lro.value.settings.quiet_hours_policy, std::string("dev_mode"));
            CHECK(verify_profile(lro.value));
            const QuietDecision qd = evaluate_quiet_hours(lro.value, 23);
            CHECK(qd.ok && qd.in_quiet_window && qd.allowed);
            CHECK_EQ(qd.token, std::string("OK:dev-mode"));
        }
    }

    // Canonical digest binds KV fields; tamper fails closed.
    {
        const Document a = PARSE_OK(R"({"schema_version":1,"settings":{
            "kv.codec":"shard","kv.bits":4,"kv.rank":8,"kv.block":32,
            "kv.error_budget":0.05,"kv.qjl":true,"kv.qjl_projections":16}})");
        const Document b = PARSE_OK("{\n \"settings\": {\"kv.qjl_projections\": 16, \"kv.qjl\": true,"
                                    " \"kv.error_budget\": 0.05, \"kv.block\": 32, \"kv.rank\": 8,"
                                    " \"kv.bits\": 4, \"kv.codec\": \"shard\"},\n \"schema_version\": 1\n}");
        const ResolvedProfile pa = RESOLVE_OK(a, ResolveInputs{});
        const ResolvedProfile pb = RESOLVE_OK(b, ResolveInputs{});
        CHECK_EQ(pa.canonical_json, pb.canonical_json);
        CHECK_EQ(pa.profile_sha256, pb.profile_sha256);
        CHECK_EQ(pa.receipt_sha256, pb.receipt_sha256);
        CHECK(pa.canonical_json.find("\"kv.codec\":\"shard\"") != std::string::npos);
        CHECK(pa.canonical_json.find("\"kv.error_budget\":0.050000") != std::string::npos);
        const size_t pos_inf = pa.canonical_json.find("\"inference.n_ctx\"");
        const size_t pos_kv = pa.canonical_json.find("\"kv.bits\"");
        const size_t pos_loop = pa.canonical_json.find("\"loop.alpha_0\"");
        CHECK(pos_inf != std::string::npos && pos_kv != std::string::npos &&
              pos_loop != std::string::npos);
        CHECK(pos_inf < pos_kv && pos_kv < pos_loop);
        ResolvedProfile changed = pa;
        changed.settings.kv_rank = 9;
        std::string err;
        CHECK(!verify_profile(changed, &err));
        CHECK(err.find("RED:digest-mismatch") != std::string::npos);
        ResolvedProfile fixed = changed;
        fixed.canonical_json = canonical_settings_json(fixed.settings);
        fixed.profile_sha256 = compute_profile_sha256(fixed.settings);
        fixed.receipt_sha256 = compute_receipt_sha256(fixed);
        CHECK(verify_profile(fixed));
        CHECK(fixed.profile_sha256 != pa.profile_sha256);

        // apply_patch / rollback and store history work for KV keys.
        auto applied = apply_patch(pa, Layer::Request, "request", Patch{
                {"kv.rank", make_int(6)}});
        CHECK(applied.ok);
        if (applied.ok) {
            CHECK_EQ(applied.value.settings.kv_rank, 6);
            CHECK(prov_layer(applied.value, "kv.rank") == "request");
            CHECK(verify_profile(applied.value));
            auto rb = rollback_keys(applied.value, pa, {"kv.rank"});
            CHECK(rb.ok);
            if (rb.ok) {
                CHECK_EQ(rb.value.settings.kv_rank, 8);
                CHECK_EQ(rb.value.profile_sha256, pa.profile_sha256);
            }
        }
        auto conflict_patch = apply_patch(pa, Layer::Request, "request", Patch{
                {"kv.qjl_projections", make_int(0)}});
        CHECK(!conflict_patch.ok);
        EXPECT_ERR(conflict_patch.error, Status::NoDataConflict,
                   "NODATA:conflict:kv-qjl-projections");
        if (applied.ok) {
            CHECK_EQ(applied.value.settings.kv_qjl_projections, 16);
        }
    }
}

// ---------------------------------------------------------------------------
// 9. Loop mode 3 (ACCELERATED_FIXED_POINT) profile schema / env / precedence
// ---------------------------------------------------------------------------

void test_loop_mode3_profile() {
    const Document base = PARSE_OK(R"({"schema_version":1})");

    // Default is mode 0 ("off"); the schema exposes all four canonical names.
    const ResolvedProfile def = RESOLVE_OK(base, ResolveInputs{});
    CHECK_EQ(def.settings.loop_mode, std::string("off"));
    CHECK(def.canonical_json.find("\"loop.mode\":\"off\"") != std::string::npos);
    CHECK(is_known_setting_key("loop.mode"));
    CHECK_EQ(env_var_for_key("loop.mode"), std::string("CYBER_LLAMA_PROFILE_LOOP_MODE"));
    const std::string manifest = schema_manifest_json();
    CHECK(manifest.find("\"key\":\"loop.mode\"") != std::string::npos);
    for (const char * name : {"off", "anchored_banach_core", "heun_rk2_midpoint",
                              "accelerated_fixed_point", "rk4_residual"}) {
        CHECK(manifest.find(std::string("\"") + name + "\"") != std::string::npos);
    }

    // Env aliases for mode 3 normalize to the canonical name.
    for (const char * token : {"3", "accelerated", "nesterov", "heavyball",
                               "heavy-ball", "ACCELERATED_FIXED_POINT"}) {
        ResolveInputs in;
        in.env["CYBER_LLAMA_PROFILE_LOOP_MODE"] = token;
        const ResolvedProfile p = RESOLVE_OK(base, in);
        CHECK_EQ(p.settings.loop_mode, std::string("accelerated_fixed_point"));
        CHECK_EQ(prov_layer(p, "loop.mode"), std::string("env"));
        CHECK_EQ(prov_source(p, "loop.mode"),
                 std::string("env:CYBER_LLAMA_PROFILE_LOOP_MODE"));
        CHECK(verify_profile(p));
    }

    // Legacy modes 0..2 stay reachable from strings and from JSON integers.
    struct LegacyCase {
        const char * json;
        const char * canonical;
    };
    const LegacyCase legacy[] = {
            {R"({"schema_version":1,"settings":{"loop.mode":"0"}})", "off"},
            {R"({"schema_version":1,"settings":{"loop.mode":"off"}})", "off"},
            {R"({"schema_version":1,"settings":{"loop.mode":"banach"}})",
             "anchored_banach_core"},
            {R"({"schema_version":1,"settings":{"loop.mode":1}})",
             "anchored_banach_core"},
            {R"({"schema_version":1,"settings":{"loop.mode":"heun"}})",
             "heun_rk2_midpoint"},
            {R"({"schema_version":1,"settings":{"loop.mode":"rk2"}})",
             "heun_rk2_midpoint"},
            {R"({"schema_version":1,"settings":{"loop.mode":2}})", "heun_rk2_midpoint"},
            {R"({"schema_version":1,"settings":{"loop.mode":3}})",
             "accelerated_fixed_point"},
    };
    for (const auto & c : legacy) {
        const ResolvedProfile p = RESOLVE_OK(PARSE_OK(c.json), ResolveInputs{});
        CHECK_EQ(p.settings.loop_mode, std::string(c.canonical));
        CHECK(verify_profile(p));
    }

    // Mode 3 with every loop bound at an accepted edge still verifies.
    {
        ResolveInputs in;
        in.request_patch["loop.enabled"] = make_bool(true);
        in.request_patch["loop.mode"] = make_string("nesterov");
        in.request_patch["loop.n_loops"] = make_int(8);
        in.request_patch["loop.core_start"] = make_int(0);
        in.request_patch["loop.core_end"] = make_int(1024);
        in.request_patch["loop.alpha_0"] = make_double(1.0);
        in.request_patch["loop.decay_gamma"] = make_double(0.01);
        in.request_patch["loop.norm_match"] = make_bool(false);
        const ResolvedProfile p = RESOLVE_OK(base, in);
        CHECK_EQ(p.settings.loop_mode, std::string("accelerated_fixed_point"));
        CHECK_EQ(p.settings.loop_n_loops, 8);
        CHECK_EQ(p.settings.loop_core_start, 0);
        CHECK_EQ(p.settings.loop_core_end, 1024);
        CHECK(!p.settings.loop_norm_match);
        CHECK(verify_profile(p));
    }

    // Precedence: file settings < model override < env < request for loop.mode.
    {
        const Document doc = PARSE_OK(R"json({
          "schema_version": 1,
          "model": "m",
          "model_overrides": {"m": {"loop.mode": "banach"}},
          "settings": {"loop.mode": "heun"}
        })json");
        const ResolvedProfile file_only = RESOLVE_OK(
                PARSE_OK(R"({"schema_version":1,"settings":{"loop.mode":"heun"}})"),
                ResolveInputs{});
        CHECK_EQ(file_only.settings.loop_mode, std::string("heun_rk2_midpoint"));
        CHECK_EQ(prov_layer(file_only, "loop.mode"), std::string("file"));
        ResolveInputs mi;
        mi.model = "m";
        const ResolvedProfile model = RESOLVE_OK(doc, mi);
        CHECK_EQ(model.settings.loop_mode, std::string("anchored_banach_core"));
        CHECK_EQ(prov_layer(model, "loop.mode"), std::string("model-override"));
        ResolveInputs env;
        env.model = "m";
        env.env["CYBER_LLAMA_PROFILE_LOOP_MODE"] = "accelerated";
        const ResolvedProfile ep = RESOLVE_OK(doc, env);
        CHECK_EQ(ep.settings.loop_mode, std::string("accelerated_fixed_point"));
        CHECK_EQ(prov_layer(ep, "loop.mode"), std::string("env"));
        env.request_patch["loop.mode"] = make_int(2);
        const ResolvedProfile rp = RESOLVE_OK(doc, env);
        CHECK_EQ(rp.settings.loop_mode, std::string("heun_rk2_midpoint"));
        CHECK_EQ(prov_layer(rp, "loop.mode"), std::string("request"));
        CHECK(verify_profile(rp));

        // Named file profile selects mode 3 by its numeric alias.
        const Document named = PARSE_OK(R"json({
          "schema_version": 1,
          "profile": "loop3",
          "profiles": {"loop3": {"loop.mode": "3"}}
        })json");
        ResolveInputs sel;
        sel.profile = "loop3";
        const ResolvedProfile np = RESOLVE_OK(named, sel);
        CHECK_EQ(np.settings.loop_mode, std::string("accelerated_fixed_point"));
        CHECK_EQ(prov_layer(np, "loop.mode"), std::string("named-profile"));
        CHECK_EQ(prov_source(np, "loop.mode"), std::string("file-profile:loop3"));
        CHECK(verify_profile(np));

        // apply_patch / rollback keep the canonical mode value.
        auto applied = apply_patch(def, Layer::Request, "request",
                                   Patch{{"loop.mode", make_string("heavyball")}});
        CHECK(applied.ok);
        if (applied.ok) {
            CHECK_EQ(applied.value.settings.loop_mode,
                     std::string("accelerated_fixed_point"));
            CHECK(prov_layer(applied.value, "loop.mode") == "request");
            CHECK(verify_profile(applied.value));
            auto rb = rollback_keys(applied.value, def, {"loop.mode"});
            CHECK(rb.ok);
            if (rb.ok) {
                CHECK_EQ(rb.value.settings.loop_mode, std::string("off"));
                CHECK_EQ(rb.value.profile_sha256, def.profile_sha256);
            }
        }
    }

    // Mode 5 is valid (ADAPTIVE_TRUST_REGION); unknown names fail closed, as
    // do wrong types.
    {
        auto reject = [&](const Value & v, Status st, const std::string & tok) {
            ResolveInputs in;
            in.request_patch["loop.mode"] = v;
            auto o = resolve_profile(base, in);
            CHECK(!o.ok);
            if (!o.ok) {
                EXPECT_ERR(o.error, st, tok);
            }
        };
        reject(make_int(-1), Status::NoDataInvalidEnum, "NODATA:invalid-enum:loop.mode");
        reject(make_int(6), Status::NoDataInvalidEnum, "NODATA:invalid-enum:loop.mode");
        reject(make_string("mode4"), Status::NoDataInvalidEnum,
               "NODATA:invalid-enum:loop.mode");
        reject(make_string(""), Status::NoDataInvalidEnum, "NODATA:invalid-enum:loop.mode");
        reject(make_bool(true), Status::NoDataTypeMismatch,
               "NODATA:type-mismatch:loop.mode");
        reject(make_double(3.0), Status::NoDataTypeMismatch,
               "NODATA:type-mismatch:loop.mode");
        auto po = parse_document_json(
                R"({"schema_version":1,"settings":{"loop.mode":"mode4"}})");
        CHECK(!po.ok);
        if (!po.ok) {
            EXPECT_ERR(po.error, Status::NoDataInvalidEnum,
                       "NODATA:invalid-enum:loop.mode");
        }

        // Mode 5 accepts the numeric value and the documented aliases.
        const auto accept = [&](const Value & v) {
            ResolveInputs in;
            in.request_patch["loop.mode"] = v;
            const ResolvedProfile o = RESOLVE_OK(base, in);
            CHECK_EQ(o.settings.loop_mode, std::string("adaptive_trust_region"));
        };
        accept(make_int(5));
        accept(make_string("5"));
        accept(make_string("adaptive"));
        accept(make_string("trust-region"));
        accept(make_string("adaptive_trust_region"));
        ResolveInputs ein;
        ein.env["CYBER_LLAMA_PROFILE_LOOP_MODE"] = "5";
        const ResolvedProfile eo = RESOLVE_OK(base, ein);
        CHECK_EQ(eo.settings.loop_mode, std::string("adaptive_trust_region"));
    }

    // Canonical roundtrip: aliases normalize to one profile digest; provenance
    // changes only the receipt digest.
    {
        const ResolvedProfile a = RESOLVE_OK(
                PARSE_OK(R"({"schema_version":1,"settings":{"loop.mode":"heavyball"}})"),
                ResolveInputs{});
        ResolveInputs req;
        req.request_patch["loop.mode"] = make_int(3);
        const ResolvedProfile b = RESOLVE_OK(base, req);
        CHECK_EQ(a.settings.loop_mode, b.settings.loop_mode);
        CHECK_EQ(a.canonical_json, b.canonical_json);
        CHECK_EQ(a.profile_sha256, b.profile_sha256);
        CHECK(a.receipt_sha256 != b.receipt_sha256);
        const size_t pos_max_kv = a.canonical_json.find("\"loop.max_kv_ratio\"");
        const size_t pos_mode = a.canonical_json.find("\"loop.mode\"");
        const size_t pos_n_loops = a.canonical_json.find("\"loop.n_loops\"");
        CHECK(pos_max_kv != std::string::npos && pos_mode != std::string::npos &&
              pos_n_loops != std::string::npos);
        CHECK(pos_max_kv < pos_mode && pos_mode < pos_n_loops);
        CHECK(verify_profile(a));
        CHECK(verify_profile(b));
        const ResolvedProfile c = RESOLVE_OK(
                PARSE_OK(R"json({"schema_version": 1, "settings": {
                    "loop.norm_match": false,
                    "loop.mode": "ACCELERATED_FIXED_POINT",
                    "loop.decay_gamma": 0.9,
                    "loop.alpha_0": 0.01,
                    "loop.core_end": -1,
                    "loop.core_start": -1,
                    "loop.n_loops": 1,
                    "loop.enabled": false,
                    "loop.adaptive_depth": false,
                    "loop.max_kv_ratio": 1.25
                }})json"),
                ResolveInputs{});
        CHECK_EQ(a.canonical_json, c.canonical_json);
        CHECK_EQ(a.profile_sha256, c.profile_sha256);
        CHECK(verify_profile(c));
        ResolvedProfile tampered = a;
        tampered.settings.loop_mode = "off";
        std::string err;
        CHECK(!verify_profile(tampered, &err));
        CHECK(err.find("RED:digest-mismatch") != std::string::npos);
    }

    // Loop bounds/conflicts still mirror looped_transformer::validate_loop_config.
    {
        auto reject = [&](const Patch & p, Status st, const std::string & tok) {
            ResolveInputs in;
            in.request_patch = p;
            auto o = resolve_profile(base, in);
            CHECK(!o.ok);
            if (!o.ok) {
                EXPECT_ERR(o.error, st, tok);
            }
        };
        Patch p;
        p["loop.mode"] = make_string("accelerated");
        p["loop.enabled"] = make_bool(true);
        p["loop.n_loops"] = make_int(1);
        reject(p, Status::NoDataConflict, "NODATA:conflict:loop-enabled-needs-n-loops");
        p["loop.n_loops"] = make_int(9);
        reject(p, Status::NoDataOutOfRange, "NODATA:out-of-range:loop.n_loops");
        p["loop.n_loops"] = make_int(2);
        p["loop.core_start"] = make_int(10);
        reject(p, Status::NoDataConflict, "NODATA:conflict:loop-core-bounds");
        p["loop.core_end"] = make_int(10);
        reject(p, Status::NoDataConflict, "NODATA:conflict:loop-core-bounds");
        p["loop.core_start"] = make_int(20);
        reject(p, Status::NoDataConflict, "NODATA:conflict:loop-core-bounds");
        p["loop.core_end"] = make_int(10);
        reject(p, Status::NoDataConflict, "NODATA:conflict:loop-core-bounds");
        p["loop.core_start"] = make_int(-1);
        p["loop.core_end"] = make_int(-1);
        p["loop.alpha_0"] = make_double(0.005);
        reject(p, Status::NoDataOutOfRange, "NODATA:out-of-range:loop.alpha_0");
        p["loop.alpha_0"] = make_double(0.35);
        p["loop.decay_gamma"] = make_double(1.0001);
        reject(p, Status::NoDataOutOfRange, "NODATA:out-of-range:loop.decay_gamma");
        p["loop.decay_gamma"] = make_double(0.65);
        // Sanity: the same mode-3 patch with valid bounds resolves.
        ResolveInputs ok_in;
        ok_in.request_patch = p;
        const ResolvedProfile ok = RESOLVE_OK(base, ok_in);
        CHECK_EQ(ok.settings.loop_mode, std::string("accelerated_fixed_point"));
        CHECK(verify_profile(ok));
    }
}

// ---------------------------------------------------------------------------
// 10. Loop mode 4 (RK4_RESIDUAL) profile schema / aliases / digest (R355)
// ---------------------------------------------------------------------------

void test_loop_mode4_profile() {
    const Document base = PARSE_OK(R"({"schema_version":1})");
    const std::string manifest = schema_manifest_json();

    // Schema manifest keeps the exact same field count (no new key), exposes
    // the additive enum members on loop.mode, and is digest-bound.
    size_t key_count = 0u;
    for (size_t pos = manifest.find("\"key\":"); pos != std::string::npos;
         pos = manifest.find("\"key\":", pos + 1u)) {
        ++key_count;
    }
    CHECK_EQ(key_count, 72u);
    CHECK(manifest.find(
                  "\"key\":\"loop.mode\",\"enum\":[\"off\",\"anchored_banach_core\","
                  "\"heun_rk2_midpoint\",\"accelerated_fixed_point\",\"rk4_residual\","
                  "\"adaptive_trust_region\"]") !=
          std::string::npos);
    CHECK_EQ(sha256_hex(manifest).size(), 64u);
    CHECK_EQ(sha256_hex(manifest),
             std::string("042a3397661c306e20cb06f956d238746470c32f299920d1802753a45e3ed80f"));

    // Default profile digest is unchanged by the additive mode-4 enum member
    // (mode 0 "off" remains the default).
    {
        const ResolvedProfile def = RESOLVE_OK(base, ResolveInputs{});
        CHECK_EQ(def.settings.loop_mode, std::string("off"));
        CHECK_EQ(def.profile_sha256,
                 std::string("4ee0ff53db1103ebdd3ad1c218c17df641ba0c9a02fd2424d15542118deed1a2"));
    }

    // Mode 4 canonical name, numeric and short aliases (case/hyphen
    // insensitive) normalize to one canonical value and one digest.
    const char * aliases[] = {"4", "rk4", "RK4", "rk4_residual", "RK4_RESIDUAL",
                              "rk4-residual", "Rk4-Residual"};
    for (const char * token : aliases) {
        ResolveInputs in;
        in.request_patch["loop.mode"] = make_string(token);
        const ResolvedProfile p = RESOLVE_OK(base, in);
        CHECK_EQ(p.settings.loop_mode, std::string("rk4_residual"));
        CHECK_EQ(prov_layer(p, "loop.mode"), "request");
        CHECK(verify_profile(p));
    }
    {
        const ResolvedProfile from_json = RESOLVE_OK(
                PARSE_OK(R"({"schema_version":1,"settings":{"loop.mode":4}})"),
                ResolveInputs{});
        CHECK_EQ(from_json.settings.loop_mode, std::string("rk4_residual"));
        ResolveInputs env;
        env.env["CYBER_LLAMA_PROFILE_LOOP_MODE"] = "rk4";
        const ResolvedProfile from_env = RESOLVE_OK(base, env);
        CHECK_EQ(from_env.settings.loop_mode, std::string("rk4_residual"));
        CHECK_EQ(prov_layer(from_env, "loop.mode"), "env");
    }

    // Alias-independent canonical digest for mode 4.
    {
        const ResolvedProfile a = RESOLVE_OK(
                PARSE_OK(R"({"schema_version":1,"settings":{"loop.mode":"rk4"}})"),
                ResolveInputs{});
        ResolveInputs req;
        req.request_patch["loop.mode"] = make_int(4);
        const ResolvedProfile b = RESOLVE_OK(base, req);
        CHECK_EQ(a.settings.loop_mode, b.settings.loop_mode);
        CHECK_EQ(a.canonical_json, b.canonical_json);
        CHECK_EQ(a.profile_sha256, b.profile_sha256);
        CHECK(a.receipt_sha256 != b.receipt_sha256);
        CHECK(a.profile_sha256 != RESOLVE_OK(base, ResolveInputs{}).profile_sha256);
        CHECK(verify_profile(a));
        CHECK(verify_profile(b));
    }

    // Mode 4 keeps the existing loop bounds/conflicts unchanged.
    {
        ResolveInputs in;
        in.request_patch["loop.enabled"] = make_bool(true);
        in.request_patch["loop.mode"] = make_string("rk4-residual");
        in.request_patch["loop.n_loops"] = make_int(2);
        in.request_patch["loop.core_start"] = make_int(0);
        in.request_patch["loop.core_end"] = make_int(1024);
        in.request_patch["loop.alpha_0"] = make_double(0.01);
        in.request_patch["loop.decay_gamma"] = make_double(1.0);
        in.request_patch["loop.max_kv_ratio"] = make_double(1.25);
        const ResolvedProfile p = RESOLVE_OK(base, in);
        CHECK_EQ(p.settings.loop_mode, std::string("rk4_residual"));
        CHECK_EQ(p.settings.loop_n_loops, 2);
        CHECK_EQ(p.settings.loop_core_end, 1024);
        CHECK(verify_profile(p));

        Patch bad = in.request_patch;
        bad["loop.enabled"] = make_bool(true);
        bad["loop.n_loops"] = make_int(1);
        ResolveInputs bin;
        bin.request_patch = bad;
        auto o = resolve_profile(base, bin);
        CHECK(!o.ok);
        if (!o.ok) {
            EXPECT_ERR(o.error, Status::NoDataConflict,
                       "NODATA:conflict:loop-enabled-needs-n-loops");
        }
        bad["loop.n_loops"] = make_int(9);
        bin.request_patch = bad;
        o = resolve_profile(base, bin);
        CHECK(!o.ok);
        if (!o.ok) {
            EXPECT_ERR(o.error, Status::NoDataOutOfRange,
                       "NODATA:out-of-range:loop.n_loops");
        }
        bad["loop.n_loops"] = make_int(2);
        bad["loop.max_kv_ratio"] = make_double(1.2501);
        bin.request_patch = bad;
        o = resolve_profile(base, bin);
        CHECK(!o.ok);
        if (!o.ok) {
            EXPECT_ERR(o.error, Status::NoDataOutOfRange,
                       "NODATA:out-of-range:loop.max_kv_ratio");
        }
    }

    // Out-of-range modes and near-miss aliases still fail closed.
    {
        auto reject = [&](const Value & v) {
            ResolveInputs in;
            in.request_patch["loop.mode"] = v;
            auto o = resolve_profile(base, in);
            CHECK(!o.ok);
            if (!o.ok) {
                EXPECT_ERR(o.error, Status::NoDataInvalidEnum,
                           "NODATA:invalid-enum:loop.mode");
            }
        };
        reject(make_int(6));
        reject(make_string("rk5"));
        reject(make_string("rk4_residual_step"));
        reject(make_string("mode4"));
    }
}

// ---------------------------------------------------------------------------
// 12. KVMP v2 wire options: schema/env/precedence/conflicts/digests
// ---------------------------------------------------------------------------

void test_kvmp_v2_profile() {
    const Document base = PARSE_OK(R"({"schema_version":1})");
    const std::string manifest = schema_manifest_json();

    // Manifest exposes every typed KVMP knob with its v1 default and bounds.
    CHECK(manifest.find("\"default\":1,\"key\":\"kv.wire_version\","
                        "\"max\":2,\"min\":1,\"type\":\"int\"") != std::string::npos);
    CHECK(manifest.find("\"default\":0,\"key\":\"kv.allocator\","
                        "\"max\":1,\"min\":0,\"type\":\"int\"") != std::string::npos);
    CHECK(manifest.find("\"default\":false,\"key\":\"kv.compact_metadata\","
                        "\"type\":\"bool\"") != std::string::npos);
    CHECK(manifest.find("\"default\":false,\"key\":\"kv.allow_w10\","
                        "\"type\":\"bool\"") != std::string::npos);
    CHECK(manifest.find("\"default\":false,\"key\":\"kv.allow_w12\","
                        "\"type\":\"bool\"") != std::string::npos);
    CHECK(manifest.find("\"default\":false,\"key\":\"kv.allow_w16\","
                        "\"type\":\"bool\"") != std::string::npos);
    const char * new_keys[] = {"kv.wire_version", "kv.compact_metadata", "kv.allow_w10",
                               "kv.allow_w12", "kv.allow_w16", "kv.allocator"};
    for (const char * key : new_keys) {
        CHECK(is_known_setting_key(key));
    }
    CHECK_EQ(env_var_for_key("kv.wire_version"),
             std::string("CYBER_LLAMA_PROFILE_KV_WIRE_VERSION"));
    CHECK_EQ(env_var_for_key("kv.compact_metadata"),
             std::string("CYBER_LLAMA_PROFILE_KV_COMPACT_METADATA"));
    CHECK_EQ(env_var_for_key("kv.allow_w10"),
             std::string("CYBER_LLAMA_PROFILE_KV_ALLOW_W10"));
    CHECK_EQ(env_var_for_key("kv.allow_w12"),
             std::string("CYBER_LLAMA_PROFILE_KV_ALLOW_W12"));
    CHECK_EQ(env_var_for_key("kv.allow_w16"),
             std::string("CYBER_LLAMA_PROFILE_KV_ALLOW_W16"));
    CHECK_EQ(env_var_for_key("kv.allocator"),
             std::string("CYBER_LLAMA_PROFILE_KV_ALLOCATOR"));

    // Defaults are v1-inert: same values as KvMpConfig, absent from canonical
    // JSON and the default profile digest is byte-identical to the R355 one.
    const ResolvedProfile def = RESOLVE_OK(base, ResolveInputs{});
    CHECK_EQ(def.settings.kv_wire_version, 1);
    CHECK(!def.settings.kv_compact_metadata);
    CHECK(!def.settings.kv_allow_w10);
    CHECK(!def.settings.kv_allow_w12);
    CHECK(!def.settings.kv_allow_w16);
    CHECK_EQ(def.settings.kv_allocator, 0);
    CHECK(prov_layer(def, "kv.wire_version") == "default");
    CHECK(prov_source(def, "kv.wire_version") == "code-default");
    for (const char * key : new_keys) {
        CHECK(def.canonical_json.find(std::string("\"") + key + "\"") == std::string::npos);
    }
    CHECK_EQ(def.profile_sha256,
             std::string("4ee0ff53db1103ebdd3ad1c218c17df641ba0c9a02fd2424d15542118deed1a2"));
    CHECK(verify_profile(def));

    // Explicit v1 defaults are inert too: same canonical JSON/profile digest
    // (only provenance, and therefore the receipt, records the source layer).
    {
        const Document explicit_defaults = PARSE_OK(R"({"schema_version":1,"settings":{
            "kv.wire_version":1,"kv.compact_metadata":false,"kv.allow_w10":false,
            "kv.allow_w12":false,"kv.allow_w16":false,"kv.allocator":0}})");
        const ResolvedProfile ed = RESOLVE_OK(explicit_defaults, ResolveInputs{});
        CHECK_EQ(ed.canonical_json, def.canonical_json);
        CHECK_EQ(ed.profile_sha256, def.profile_sha256);
        CHECK(ed.receipt_sha256 != def.receipt_sha256);
        CHECK(verify_profile(ed));
    }

    // A fully-populated v2 mixed-precision profile is valid and digest-bound.
    const Document v2doc = PARSE_OK(R"({"schema_version":1,"settings":{
        "kv.codec":"kv-mixed-precision","kv.block":64,"kv.error_budget":0.05,
        "kv.wire_version":2,"kv.compact_metadata":true,
        "kv.allow_w10":true,"kv.allow_w12":true,"kv.allow_w16":true,
        "kv.allocator":1}})");
    const ResolvedProfile v2 = RESOLVE_OK(v2doc, ResolveInputs{});
    CHECK_EQ(v2.settings.kv_codec, std::string("kv-mixed-precision"));
    CHECK_EQ(v2.settings.kv_wire_version, 2);
    CHECK(v2.settings.kv_compact_metadata);
    CHECK(v2.settings.kv_allow_w10);
    CHECK(v2.settings.kv_allow_w12);
    CHECK(v2.settings.kv_allow_w16);
    CHECK_EQ(v2.settings.kv_allocator, 1);
    CHECK_EQ(v2.settings.kv_block, 64);
    CHECK(v2.canonical_json.find("\"kv.wire_version\":2") != std::string::npos);
    CHECK(v2.canonical_json.find("\"kv.compact_metadata\":true") != std::string::npos);
    CHECK(v2.canonical_json.find("\"kv.allow_w10\":true") != std::string::npos);
    CHECK(v2.canonical_json.find("\"kv.allow_w12\":true") != std::string::npos);
    CHECK(v2.canonical_json.find("\"kv.allow_w16\":true") != std::string::npos);
    CHECK(v2.canonical_json.find("\"kv.allocator\":1") != std::string::npos);
    CHECK(v2.profile_sha256 != def.profile_sha256);
    CHECK(v2.receipt_sha256 != def.receipt_sha256);
    CHECK(verify_profile(v2));

    // wire_version=2 alone and allocator=1 on the v1 wire are both valid,
    // mirroring kv_mp_config_valid (refinement is wire-version independent).
    {
        const ResolvedProfile w2 = RESOLVE_OK(
                PARSE_OK(R"({"schema_version":1,"settings":{
                    "kv.codec":"kv-mixed-precision","kv.error_budget":0.05,
                    "kv.wire_version":2}})"),
                ResolveInputs{});
        CHECK_EQ(w2.settings.kv_wire_version, 2);
        CHECK(!w2.settings.kv_compact_metadata);
        CHECK(verify_profile(w2));

        const ResolvedProfile a1 = RESOLVE_OK(
                PARSE_OK(R"({"schema_version":1,"settings":{
                    "kv.codec":"kv-mixed-precision","kv.error_budget":0.05,
                    "kv.allocator":1}})"),
                ResolveInputs{});
        CHECK_EQ(a1.settings.kv_wire_version, 1);
        CHECK_EQ(a1.settings.kv_allocator, 1);
        CHECK(verify_profile(a1));
    }

    // Precedence: named profile < file settings < model override < env < request.
    {
        const Document layers = PARSE_OK(R"({
            "schema_version":1,
            "profile":"kvmp-v2",
            "profiles":{"kvmp-v2":{
                "kv.codec":"kv-mixed-precision","kv.block":64,
                "kv.error_budget":0.05,"kv.wire_version":2}},
            "settings":{"kv.compact_metadata":true},
            "model_overrides":{"m":{"kv.allow_w10":true}}
        })");
        ResolveInputs in;
        in.model = "m";
        in.env["CYBER_LLAMA_PROFILE_KV_ALLOW_W12"] = "on";
        in.env["CYBER_LLAMA_PROFILE_KV_ALLOCATOR"] = "1";
        in.request_patch["kv.allow_w16"] = make_bool(true);
        const ResolvedProfile p = RESOLVE_OK(layers, in);
        CHECK_EQ(p.settings.kv_wire_version, 2);
        CHECK(p.settings.kv_compact_metadata);
        CHECK(p.settings.kv_allow_w10);
        CHECK(p.settings.kv_allow_w12);
        CHECK(p.settings.kv_allow_w16);
        CHECK_EQ(p.settings.kv_allocator, 1);
        CHECK(prov_layer(p, "kv.wire_version") == "named-profile");
        CHECK(prov_layer(p, "kv.compact_metadata") == "file");
        CHECK(prov_layer(p, "kv.allow_w10") == "model-override");
        CHECK(prov_layer(p, "kv.allow_w12") == "env");
        CHECK(prov_layer(p, "kv.allocator") == "env");
        CHECK(prov_layer(p, "kv.allow_w16") == "request");
        CHECK(verify_profile(p));

        // Env overrides a model override; request still wins.
        ResolveInputs env_win = in;
        env_win.env["CYBER_LLAMA_PROFILE_KV_ALLOW_W10"] = "0";
        const ResolvedProfile pw = RESOLVE_OK(layers, env_win);
        CHECK(!pw.settings.kv_allow_w10);
        CHECK(prov_layer(pw, "kv.allow_w10") == "env");
        CHECK(verify_profile(pw));
    }

    // Env-only v2 configuration (bool/int parsers) resolves.
    {
        ResolveInputs e;
        e.env["CYBER_LLAMA_PROFILE_KV_CODEC"] = "kv-mixed-precision";
        e.env["CYBER_LLAMA_PROFILE_KV_ERROR_BUDGET"] = "0.05";
        e.env["CYBER_LLAMA_PROFILE_KV_WIRE_VERSION"] = "2";
        e.env["CYBER_LLAMA_PROFILE_KV_COMPACT_METADATA"] = "yes";
        e.env["CYBER_LLAMA_PROFILE_KV_ALLOW_W10"] = "1";
        e.env["CYBER_LLAMA_PROFILE_KV_ALLOW_W12"] = "ON";
        e.env["CYBER_LLAMA_PROFILE_KV_ALLOW_W16"] = "true";
        e.env["CYBER_LLAMA_PROFILE_KV_ALLOCATOR"] = "1";
        const ResolvedProfile ep = RESOLVE_OK(base, e);
        CHECK_EQ(ep.settings.kv_wire_version, 2);
        CHECK(ep.settings.kv_compact_metadata);
        CHECK(ep.settings.kv_allow_w10);
        CHECK(ep.settings.kv_allow_w12);
        CHECK(ep.settings.kv_allow_w16);
        CHECK_EQ(ep.settings.kv_allocator, 1);
        CHECK(prov_source(ep, "kv.wire_version") ==
              "env:CYBER_LLAMA_PROFILE_KV_WIRE_VERSION");
        CHECK(verify_profile(ep));
    }

    // Explicit defaults stay inert for lossless codecs (no conflict when unset).
    {
        const Document lossless = PARSE_OK(R"({"schema_version":1,"settings":{
            "kv.codec":"lossless","kv.wire_version":1,"kv.compact_metadata":false,
            "kv.allow_w10":false,"kv.allow_w12":false,"kv.allow_w16":false,
            "kv.allocator":0}})");
        CHECK_EQ(RESOLVE_OK(lossless, ResolveInputs{}).settings.kv_codec,
                 std::string("lossless"));
    }

    // Conflicts / bounds / types / unsafe / secret rejection.
    {
        auto reject = [](const char * json, Status st, const std::string & tok) {
            auto parsed = parse_document_json(json);
            ++g_checks;
            if (!parsed.ok) {
                expect_error_at(__LINE__, parsed.error, st, tok);
                return;
            }
            auto o = resolve_profile(parsed.value, ResolveInputs{});
            if (o.ok) {
                fail_line(__LINE__, std::string("expected reject ") + tok);
                return;
            }
            expect_error_at(__LINE__, o.error, st, tok);
        };
        // Non-default KVMP options require the mixed-precision codec.
        reject(R"({"schema_version":1,"settings":{"kv.codec":"ckv2","kv.wire_version":2}})",
               Status::NoDataConflict, "NODATA:conflict:kv-kvmp-v2-codec");
        reject(R"({"schema_version":1,"settings":{"kv.codec":"lossless","kv.compact_metadata":true}})",
               Status::NoDataConflict, "NODATA:conflict:kv-kvmp-v2-codec");
        reject(R"({"schema_version":1,"settings":{"kv.codec":"mps","kv.rank":8,"kv.error_budget":0.05,"kv.allow_w10":true}})",
               Status::NoDataConflict, "NODATA:conflict:kv-kvmp-v2-codec");
        reject(R"({"schema_version":1,"settings":{"kv.codec":"shard","kv.bits":4,"kv.rank":8,"kv.block":32,"kv.error_budget":0.05,"kv.allocator":1}})",
               Status::NoDataConflict, "NODATA:conflict:kv-kvmp-v2-codec");

        // v1 wire + any v2-only feature fails closed.
        const char * v2_only[] = {"\"kv.compact_metadata\":true", "\"kv.allow_w10\":true",
                                  "\"kv.allow_w12\":true", "\"kv.allow_w16\":true"};
        for (const char * fragment : v2_only) {
            const std::string json =
                    std::string("{\"schema_version\":1,\"settings\":{\"kv.codec\":"
                                "\"kv-mixed-precision\",\"kv.error_budget\":0.05,") +
                    fragment + "}}";
            reject(json.c_str(), Status::NoDataConflict,
                   "NODATA:conflict:kv-kvmp-v2-needs-wire-v2");
        }

        // Existing lossy safety gates still apply to v2 profiles.
        reject(R"({"schema_version":1,"settings":{"kv.codec":"kv-mixed-precision","kv.error_budget":0.05,"kv.wire_version":2,"kv.pinned":false}})",
               Status::RedUnsafeOption, "RED:unsafe-option:kv-pinned-lossy");
        reject(R"({"schema_version":1,"settings":{"kv.codec":"kv-mixed-precision","kv.wire_version":2}})",
               Status::NoDataConflict, "NODATA:conflict:kv-error-budget");
        reject(R"({"schema_version":1,"settings":{"kv.codec":"kv-mixed-precision","kv.error_budget":0.05,"kv.wire_version":2,"kv.block":48}})",
               Status::NoDataConflict, "NODATA:conflict:kv-kvmp-block-pow2");
        reject(R"({"schema_version":1,"settings":{"kv.codec":"kv-mixed-precision","kv.error_budget":0.05,"kv.wire_version":2,"kv.bits":8}})",
               Status::NoDataConflict, "NODATA:conflict:kv-kvmp-fields");

        // Bounds and types.
        reject(R"({"schema_version":1,"settings":{"kv.wire_version":0}})",
               Status::NoDataOutOfRange, "NODATA:out-of-range:kv.wire_version");
        reject(R"({"schema_version":1,"settings":{"kv.wire_version":3}})",
               Status::NoDataOutOfRange, "NODATA:out-of-range:kv.wire_version");
        reject(R"({"schema_version":1,"settings":{"kv.allocator":2}})",
               Status::NoDataOutOfRange, "NODATA:out-of-range:kv.allocator");
        reject(R"({"schema_version":1,"settings":{"kv.allocator":-1}})",
               Status::NoDataOutOfRange, "NODATA:out-of-range:kv.allocator");
        reject(R"({"schema_version":1,"settings":{"kv.wire_version":true}})",
               Status::NoDataTypeMismatch, "NODATA:type-mismatch:kv.wire_version");
        reject(R"({"schema_version":1,"settings":{"kv.compact_metadata":1}})",
               Status::NoDataTypeMismatch, "NODATA:type-mismatch:kv.compact_metadata");

        // Secret-like values are rejected without being echoed.
        reject(R"({"schema_version":1,"settings":{"kv.allow_w10":"x api_key=abc"}})",
               Status::RedSecretRejected, "RED:secret-rejected:kv.allow_w10");
        reject(R"({"schema_version":1,"settings":{"kv.allocator":"x password=hunter2"}})",
               Status::RedSecretRejected, "RED:secret-rejected:kv.allocator");

        // Env parsing errors keep the typed tokens.
        {
            const Document envdoc = PARSE_OK(R"({"schema_version":1})");
            ResolveInputs ei;
            ei.env["CYBER_LLAMA_PROFILE_KV_WIRE_VERSION"] = "abc";
            auto eo = resolve_profile(envdoc, ei);
            CHECK(!eo.ok);
            EXPECT_ERR(eo.error, Status::NoDataTypeMismatch,
                       "NODATA:type-mismatch:kv.wire_version");
            ei.env.clear();
            ei.env["CYBER_LLAMA_PROFILE_KV_ALLOW_W16"] = "maybe";
            auto eo2 = resolve_profile(envdoc, ei);
            CHECK(!eo2.ok);
            EXPECT_ERR(eo2.error, Status::NoDataTypeMismatch,
                       "NODATA:type-mismatch:kv.allow_w16");
        }

        // A non-fail_closed quiet layer still blocks a lossy v2 profile.
        {
            const Document lossy = PARSE_OK(R"({"schema_version":1,"settings":{
                "kv.codec":"kv-mixed-precision","kv.error_budget":0.05,
                "kv.wire_version":2}})");
            ResolveInputs dev;
            dev.env["CYBER_LLAMA_DEV_MODE"] = "1";
            auto dro = resolve_profile(lossy, dev);
            CHECK(!dro.ok);
            EXPECT_ERR(dro.error, Status::NoDataConflict,
                       "NODATA:conflict:lossy-kv-quiet-policy");
            ResolveInputs req;
            req.request_patch["scheduler.quiet_hours_policy"] = make_string("override");
            auto rro = resolve_profile(lossy, req);
            CHECK(!rro.ok);
            EXPECT_ERR(rro.error, Status::NoDataConflict,
                       "NODATA:conflict:lossy-kv-quiet-policy");
        }
    }

    // Canonical roundtrip: canonical JSON is itself a valid document and
    // re-resolves to the same settings/digest.
    {
        const Document round = PARSE_OK(v2.canonical_json);
        const ResolvedProfile rr = RESOLVE_OK(round, ResolveInputs{});
        CHECK_EQ(rr.canonical_json, v2.canonical_json);
        CHECK_EQ(rr.profile_sha256, v2.profile_sha256);
        CHECK_EQ(rr.settings.kv_wire_version, 2);
        CHECK_EQ(rr.settings.kv_allocator, 1);
        CHECK(verify_profile(rr));
    }

    // Tamper fails closed; re-deriving the digests restores verification.
    {
        ResolvedProfile t = v2;
        t.settings.kv_compact_metadata = false;
        std::string err;
        CHECK(!verify_profile(t, &err));
        CHECK(err.find("RED:digest-mismatch") != std::string::npos);
        ResolvedProfile t2 = v2;
        t2.settings.kv_wire_version = 1;
        CHECK(!verify_profile(t2, &err));
        CHECK(err.find("RED:digest-mismatch") != std::string::npos);
        ResolvedProfile t3 = v2;
        t3.settings.kv_allocator = 0;
        CHECK(!verify_profile(t3, &err));

        ResolvedProfile fixed = t;
        fixed.canonical_json = canonical_settings_json(fixed.settings);
        fixed.profile_sha256 = compute_profile_sha256(fixed.settings);
        fixed.receipt_sha256 = compute_receipt_sha256(fixed);
        CHECK(verify_profile(fixed));
        CHECK(fixed.profile_sha256 != v2.profile_sha256);
    }

    // Diff / apply / rollback cover the new keys.
    {
        const std::vector<ProfileChange> changes = diff_profiles(def, v2);
        CHECK(has_change(changes, "kv.wire_version", make_int(1), make_int(2)));
        CHECK(has_change(changes, "kv.compact_metadata", make_bool(false), make_bool(true)));
        CHECK(has_change(changes, "kv.allocator", make_int(0), make_int(1)));

        auto applied = apply_patch(def, Layer::Request, "request", Patch{
                {"kv.codec", make_string("kv-mixed-precision")},
                {"kv.error_budget", make_double(0.05)},
                {"kv.wire_version", make_int(2)},
                {"kv.compact_metadata", make_bool(true)}});
        CHECK(applied.ok);
        if (applied.ok) {
            CHECK_EQ(applied.value.settings.kv_wire_version, 2);
            CHECK(applied.value.settings.kv_compact_metadata);
            CHECK(prov_layer(applied.value, "kv.wire_version") == "request");
            CHECK(verify_profile(applied.value));
            auto rb = rollback_keys(applied.value, def,
                                    {"kv.codec", "kv.error_budget",
                                     "kv.wire_version", "kv.compact_metadata"});
            CHECK(rb.ok);
            if (rb.ok) {
                CHECK_EQ(rb.value.settings.kv_wire_version, 1);
                CHECK(!rb.value.settings.kv_compact_metadata);
                CHECK_EQ(rb.value.profile_sha256, def.profile_sha256);
                CHECK(verify_profile(rb.value));
            }
        }
    }
}

} // namespace

int main() {
    test_hash_and_scope();
    test_defaults_and_schema();
    test_precedence_and_overrides();
    test_validation_rejections();
    test_file_loader_and_parser_caps();
    test_canonical_and_tamper();
    test_quiet_hours_policy();
    test_merge_diff_rollback_store();
    test_kv_compression_policy();
    test_loop_mode3_profile();
    test_loop_mode4_profile();
    test_kvmp_v2_profile();

    std::cout << "runtime_profiles checks=" << g_checks << " failures=" << g_failures << "\n";
    if (g_failures != 0) {
        std::cerr << "R161 runtime_profiles: FAILED (" << g_failures << " failures)\n";
        return 1;
    }
    std::cout << "R161 runtime_profiles: OK (" << g_checks << " checks)\n";
    return 0;
}
