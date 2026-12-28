// SPDX-License-Identifier: MIT
// Provenance-Declaration: cyber-llama fork addition (commit 128a487c7, module server_kv_options_wiring; rights MIT-llama-fork; base LICENSE MIT, NOTICE.cyber.md).
// Origin: standard-engineering.
// Clean-room: authored for cyber-llama from published algorithms, standard mathematics, public specifications and concept-level design notes; no third-party or sibling-repository code copied (NOTICE.cyber.md section 2).
// Provenance note: author declaration observed on disk; not an independent legal attestation.
// Standalone C++17 unit test for the R280 integration of the R257 typed
// server KV-options adapter into the R265 prompt-cache/checkpoint storage
// codec seam of tools/server/server-context.cpp.
//
// The test compiles only the additive wrapper section of server-context.cpp
// via CYBER_LLAMA_SERVER_KV_CACHE_CODEC_STANDALONE_TEST and links the typed
// adapter (src/cyber/server_kv_options.cpp) plus the guard/entropy helpers.
// Fixtures are synthetic envp/profile/request inputs and synthetic state bytes;
// no model, server or network is touched.

#define CYBER_LLAMA_SERVER_KV_CACHE_CODEC_STANDALONE_TEST 1
#include "../../tools/server/server-context.cpp"

#include <cstdio>
#include <cstdlib>
#include <string>
#include <utility>
#include <vector>

namespace {

using namespace cyber_kv_cache_codec;
namespace skv = cyber_llama::serverkv;

using EnvPair = std::pair<std::string, std::string>;
using EnvVec = std::vector<EnvPair>;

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
#define CHECK_MSG(expr, msg) g_tr.check((expr), #expr, __FILE__, __LINE__, (msg))

std::vector<uint8_t> pattern_bytes(size_t n, uint8_t seed = 0) {
    std::vector<uint8_t> out(n, 0);
    for (size_t i = 0; i < n; ++i) {
        if ((i % 64) < 40) {
            out[i] = static_cast<uint8_t>((seed + (i / 64) * 3) & 0xff);
        } else {
            out[i] = static_cast<uint8_t>((seed ^ i) & 0x0f);
        }
    }
    return out;
}

struct EnvArray {
    std::vector<std::string> storage;
    std::vector<const char *> ptrs;

    explicit EnvArray(const std::vector<std::string> & entries) : storage(entries) {
        ptrs.reserve(storage.size() + 1);
        for (const std::string & s : storage) {
            ptrs.push_back(s.c_str());
        }
        ptrs.push_back(nullptr);
    }

    const char * const * data() const { return ptrs.data(); }
};

Config resolve_cfg(const std::vector<std::string> & entries,
                   const std::string & profile = std::string(),
                   const std::vector<std::string> & request = std::vector<std::string>()) {
    EnvArray env(entries);
    return config_from_envp(env.data(), profile, request, false);
}

void check_reject(const char * label,
                  const Config & cfg,
                  const char * expected_reason,
                  int32_t expected_code) {
    CHECK_MSG(!cfg.valid, std::string(label) + ": must be invalid");
    CHECK_MSG(cfg.codec == Codec::Lossless, std::string(label) + ": fail closed to lossless");
    CHECK_MSG(!is_enabled(cfg), std::string(label) + ": disabled/inert");
    CHECK_MSG(cfg.reason == expected_reason,
              std::string(label) + ": reason='" + cfg.reason + "' expected='" + expected_reason + "'");
    CHECK_MSG(cfg.status == expected_reason,
              std::string(label) + ": status='" + cfg.status + "' expected='" + expected_reason + "'");
    CHECK_MSG(cfg.status_code == expected_code,
              std::string(label) + ": status_code=" + std::to_string(cfg.status_code) +
                  " expected=" + std::to_string(expected_code));
    CHECK_MSG(!cfg.receipt_valid, std::string(label) + ": receipt_valid must be false");
    CHECK_MSG(cfg.config_canonical.empty(), std::string(label) + ": no canonical on reject");
    CHECK_MSG(cfg.config_sha256.empty(), std::string(label) + ": no sha on reject");
    const std::string fields = config_log_fields(cfg);
    CHECK_MSG(fields.find("NODATA") != std::string::npos ||
                  fields.find("RED:") != std::string::npos,
              std::string(label) + ": log fields carry typed status");
}

void test_default_lossless_and_receipt() {
    const Config cfg = resolve_cfg({});
    CHECK(!cfg.requested);
    CHECK(cfg.valid);
    CHECK(cfg.codec == Codec::Lossless);
    CHECK(!is_enabled(cfg));
    CHECK(cfg.reason == "OK");
    CHECK(cfg.status == "OK");
    CHECK(cfg.status_code == 0);
    CHECK(cfg.receipt_valid);
    CHECK(cfg.typed_codec == "lossless");
    CHECK(cfg.applied_sources == "default");
    CHECK(cfg.config_canonical.rfind("schema=server_kv_options_v1\n", 0) == 0);
    CHECK(cfg.config_sha256.size() == 64u);

    const skv::KvOptionsResult expected = skv::parse_and_resolve("", EnvVec{}, {"codec=lossless"});
    CHECK(expected.ok());
    CHECK(cfg.config_sha256 == expected.sha256);
    CHECK(cfg.config_canonical == expected.canonical);

    // Explicit lossless is content-addressed to the same receipt digest.
    const Config explicit_lossless = resolve_cfg({"CYBER_LLAMA_KV_CACHE_CODEC=lossless"});
    CHECK(explicit_lossless.requested);
    CHECK(explicit_lossless.valid);
    CHECK(explicit_lossless.codec == Codec::Lossless);
    CHECK(!is_enabled(explicit_lossless));
    CHECK(explicit_lossless.config_sha256 == cfg.config_sha256);

    // Default encode/decode is bit-identical inert pass-through.
    const std::vector<uint8_t> raw = pattern_bytes(4096, 7);
    std::vector<uint8_t> out;
    std::string reason;
    CHECK(encode(raw, out, &reason, cfg));
    CHECK(out == raw);
    CHECK(reason == "OK");
    out.clear();
    CHECK(decode(raw, out, &reason, cfg));
    CHECK(out == raw);
    CHECK(reason == "OK");
}

void test_legacy_env_codec_matrix() {
    struct Case {
        const char * value;
        Codec expected;
        bool enabled;
    };
    const Case cases[] = {
        {"lossless", Codec::Lossless, false},
        {"kvql8", Codec::Kvql8, true},
        {"kvql4", Codec::Kvql4, true},
        {"shard", Codec::Shard, true},
        {"astr", Codec::Astr, true},
        {"stack", Codec::Stack, true},
    };
    for (const Case & tc : cases) {
        const std::vector<std::string> entries = {
            std::string("CYBER_LLAMA_KV_CACHE_CODEC=") + tc.value,
        };
        const Config cfg = resolve_cfg(entries);
        CHECK_MSG(cfg.requested, tc.value);
        CHECK_MSG(cfg.valid && cfg.reason == "OK", tc.value);
        CHECK_MSG(cfg.codec == tc.expected, tc.value);
        CHECK_MSG(is_enabled(cfg) == tc.enabled, tc.value);
        CHECK_MSG(cfg.config_sha256.size() == 64u, tc.value);
        CHECK_MSG(cfg.receipt_valid, tc.value);
    }

    // Legacy stack default resolves to valid typed stack config and still
    // round-trips opaque serialized state bytes losslessly.
    const Config stack_cfg = resolve_cfg({"CYBER_LLAMA_KV_CACHE_CODEC=stack"});
    CHECK(stack_cfg.valid && stack_cfg.codec == Codec::Stack);
    const std::vector<uint8_t> raw = pattern_bytes(8192, 11);
    std::vector<uint8_t> stored;
    std::vector<uint8_t> decoded;
    std::string reason;
    CHECK(encode(raw, stored, &reason, stack_cfg));
    CHECK(stored.size() > kPrefixBytes);
    CHECK(std::memcmp(stored.data(), kPrefix, kPrefixBytes) == 0);
    CHECK(decode(stored, decoded, &reason, stack_cfg));
    CHECK(decoded == raw);
}

void test_legacy_unknown_and_secret_rejections() {
    for (const char * value : {"not-a-codec", "ckv2", "KVQL8"}) {
        const Config cfg = resolve_cfg({std::string("CYBER_LLAMA_KV_CACHE_CODEC=") + value});
        check_reject(value, cfg, "NODATA:unknown-kv-cache-codec",
                     static_cast<int32_t>(skv::StatusCode::UnsupportedCodec));
        CHECK(cfg.requested);
        std::vector<uint8_t> out;
        std::string reason;
        const uint64_t errors_before = g_errors_total.load();
        CHECK(!encode(pattern_bytes(128, 1), out, &reason, cfg));
        CHECK(out.empty());
        CHECK(reason == "NODATA:unknown-kv-cache-codec");
        CHECK(!decode(pattern_bytes(128, 1), out, &reason, cfg));
        CHECK(out.empty());
        CHECK(g_errors_total.load() >= errors_before + 2);
    }

    const Config secret_legacy = resolve_cfg({"CYBER_LLAMA_KV_CACHE_CODEC=sk-live-abc"});
    check_reject("legacy-secret", secret_legacy, "RED:secret-detected",
                 static_cast<int32_t>(skv::StatusCode::SecretDetected));
    const std::string fields = config_log_fields(secret_legacy);
    CHECK(fields.find("sk-live") == std::string::npos);
    CHECK(secret_legacy.config_canonical.find("sk-live") == std::string::npos);
}

void test_typed_env_and_digest_compatibility() {
    // Typed env shard config digest must match the R257 adapter verbatim.
    const Config shard_cfg = resolve_cfg({
        "CYBER_LLAMA_SERVER_KV_CODEC=shard",
        "CYBER_LLAMA_SERVER_KV_BITS=8",
        "CYBER_LLAMA_SERVER_KV_RANK=16",
        "CYBER_LLAMA_SERVER_KV_BLOCK=64",
    });
    CHECK(shard_cfg.requested);
    CHECK(shard_cfg.valid && shard_cfg.codec == Codec::Shard);
    CHECK(shard_cfg.typed_codec == "shard");
    const skv::KvOptionsResult direct_shard = skv::parse_and_resolve(
        "",
        EnvVec{
            {"CYBER_LLAMA_SERVER_KV_CODEC", "shard"},
            {"CYBER_LLAMA_SERVER_KV_BITS", "8"},
            {"CYBER_LLAMA_SERVER_KV_RANK", "16"},
            {"CYBER_LLAMA_SERVER_KV_BLOCK", "64"},
        },
        {});
    CHECK(direct_shard.ok());
    CHECK(shard_cfg.config_sha256 == direct_shard.sha256);
    CHECK(shard_cfg.config_canonical == direct_shard.canonical);

    // Same accepted R265 codec names via the typed env prefix.
    struct Case { const char * codec; Codec expected; };
    const Case cases[] = {
        {"lossless", Codec::Lossless},
        {"kvql8", Codec::Kvql8},
        {"kvql4", Codec::Kvql4},
        {"shard", Codec::Shard},
        {"astr", Codec::Astr},
        {"stack", Codec::Stack},
    };
    for (const Case & tc : cases) {
        const Config cfg = resolve_cfg({std::string("CYBER_LLAMA_SERVER_KV_CODEC=") + tc.codec});
        CHECK_MSG(cfg.requested && cfg.valid, tc.codec);
        CHECK_MSG(cfg.codec == tc.expected, tc.codec);
        CHECK_MSG(cfg.config_sha256.size() == 64u, tc.codec);
    }

    // Typed kvql8/kvql4 aliases resolve to bits=8 / bits=4 typed kvql.
    const Config kvql8 = resolve_cfg({"CYBER_LLAMA_SERVER_KV_CODEC=kvql8"});
    CHECK(kvql8.valid && kvql8.codec == Codec::Kvql8 && kvql8.typed_codec == "kvql");
    CHECK(kvql8.config_canonical.find("codec=kvql\n") != std::string::npos);
    CHECK(kvql8.config_canonical.find("bits=8\n") != std::string::npos);
    const Config kvql4 = resolve_cfg({"CYBER_LLAMA_SERVER_KV_CODEC=kvql4"});
    CHECK(kvql4.valid && kvql4.codec == Codec::Kvql4 && kvql4.typed_codec == "kvql");
    CHECK(kvql4.config_canonical.find("bits=4\n") != std::string::npos);

    // Request overrides use the same accepted codec names and default stack.
    const Config req_kvql4 = resolve_cfg({}, "", {"codec=kvql4"});
    CHECK(req_kvql4.valid && req_kvql4.codec == Codec::Kvql4);
    CHECK(req_kvql4.applied_sources == "request");
    const Config req_stack = resolve_cfg({}, "", {"--codec=stack"});
    CHECK(req_stack.valid && req_stack.codec == Codec::Stack);
    CHECK(req_stack.receipt_valid);
}

void test_precedence_profile_env_request() {
    const std::string profile =
        "# profile defaults\n"
        "codec=shard\n"
        "rank=8\n"
        "bits=4\n"
        "block=32\n";
    const std::vector<std::string> env_entries = {
        "CYBER_LLAMA_SERVER_KV_PROFILE=" + profile,
        "CYBER_LLAMA_SERVER_KV_CODEC=astr",
        "CYBER_LLAMA_SERVER_KV_BITS=6",
        "CYBER_LLAMA_SERVER_KV_RANK=24",
        "CYBER_LLAMA_SERVER_KV_BLOCK=32",
    };
    const std::vector<std::string> request = {"rank=12"};
    const Config cfg = resolve_cfg(env_entries, "", request);
    CHECK(cfg.requested);
    CHECK(cfg.valid && cfg.codec == Codec::Astr);
    CHECK(cfg.typed_codec == "astr");
    CHECK(cfg.applied_sources == "profile,env,request");
    CHECK(cfg.config_canonical.find("codec=astr\n") != std::string::npos);
    CHECK(cfg.config_canonical.find("rank=12\n") != std::string::npos);
    CHECK(cfg.config_canonical.find("bits=6\n") != std::string::npos);
    CHECK(cfg.config_canonical.find("block=32\n") != std::string::npos);

    const skv::KvOptionsResult direct = skv::parse_and_resolve(
        profile,
        EnvVec{
            {"CYBER_LLAMA_SERVER_KV_CODEC", "astr"},
            {"CYBER_LLAMA_SERVER_KV_BITS", "6"},
            {"CYBER_LLAMA_SERVER_KV_RANK", "24"},
            {"CYBER_LLAMA_SERVER_KV_BLOCK", "32"},
        },
        request);
    CHECK(direct.ok());
    CHECK(cfg.config_sha256 == direct.sha256);
    CHECK(cfg.config_canonical == direct.canonical);

    // Explicit profile argument also participates below env/request.
    const Config cfg_arg = resolve_cfg(
        {"CYBER_LLAMA_SERVER_KV_RANK=12"},
        profile,
        {});
    CHECK(cfg_arg.valid && cfg_arg.codec == Codec::Shard);
    CHECK(cfg_arg.applied_sources == "profile,env");
}

void test_invalid_bounds_conflicts_and_secrets() {
    check_reject("typed-unsupported-name",
                 resolve_cfg({"CYBER_LLAMA_SERVER_KV_CODEC=bogus"}),
                 "NODATA:unsupported-codec",
                 static_cast<int32_t>(skv::StatusCode::UnsupportedCodec));
    check_reject("typed-unwired-ckv2",
                 resolve_cfg({"CYBER_LLAMA_SERVER_KV_CODEC=ckv2"}),
                 "NODATA:unsupported-codec",
                 static_cast<int32_t>(skv::StatusCode::UnsupportedCodec));
    check_reject("typed-unwired-mps",
                 resolve_cfg({"CYBER_LLAMA_SERVER_KV_CODEC=mps"}),
                 "NODATA:unsupported-codec",
                 static_cast<int32_t>(skv::StatusCode::UnsupportedCodec));
    check_reject("typed-unwired-kvql6",
                 resolve_cfg({"CYBER_LLAMA_SERVER_KV_CODEC=kvql",
                              "CYBER_LLAMA_SERVER_KV_BITS=6"}),
                 "NODATA:unsupported-codec",
                 static_cast<int32_t>(skv::StatusCode::UnsupportedCodec));

    check_reject("bits-out-of-range",
                 resolve_cfg({"CYBER_LLAMA_SERVER_KV_CODEC=shard",
                              "CYBER_LLAMA_SERVER_KV_BITS=13"}),
                 "RED:out-of-range",
                 static_cast<int32_t>(skv::StatusCode::OutOfRange));
    check_reject("unsafe-pinned-off",
                 resolve_cfg({"CYBER_LLAMA_SERVER_KV_CODEC=shard",
                              "CYBER_LLAMA_SERVER_KV_PINNED=off"}),
                 "RED:unsafe-config",
                 static_cast<int32_t>(skv::StatusCode::UnsafeConfig));
    check_reject("unsafe-zero-budget-no-fallback",
                 resolve_cfg({"CYBER_LLAMA_SERVER_KV_CODEC=shard",
                              "CYBER_LLAMA_SERVER_KV_ERROR_BUDGET=0",
                              "CYBER_LLAMA_SERVER_KV_FALLBACK=off"}),
                 "RED:unsafe-config",
                 static_cast<int32_t>(skv::StatusCode::UnsafeConfig));
    check_reject("conflict-qjl",
                 resolve_cfg({"CYBER_LLAMA_SERVER_KV_CODEC=shard",
                              "CYBER_LLAMA_SERVER_KV_RANK=8",
                              "CYBER_LLAMA_SERVER_KV_QJL=off",
                              "CYBER_LLAMA_SERVER_KV_QJL_PROJECTIONS=8"}),
                 "RED:conflict",
                 static_cast<int32_t>(skv::StatusCode::Conflict));
    check_reject("conflict-kvql8-bits4",
                 resolve_cfg({"CYBER_LLAMA_SERVER_KV_CODEC=kvql8",
                              "CYBER_LLAMA_SERVER_KV_BITS=4"}),
                 "RED:conflict",
                 static_cast<int32_t>(skv::StatusCode::Conflict));

    check_reject("env-injection-value",
                 resolve_cfg({"CYBER_LLAMA_SERVER_KV_CODEC=mps;rm -rf /"}),
                 "RED:env-injection",
                 static_cast<int32_t>(skv::StatusCode::EnvInjection));
    check_reject("env-injection-name",
                 resolve_cfg({"CYBER_LLAMA_SERVER_KV_COD-EC=mps"}),
                 "RED:env-injection",
                 static_cast<int32_t>(skv::StatusCode::EnvInjection));
    check_reject("env-unknown-option",
                 resolve_cfg({"CYBER_LLAMA_SERVER_KV_BOGUS=1"}),
                 "NODATA:unknown-option",
                 static_cast<int32_t>(skv::StatusCode::UnknownOption));
    check_reject("secret-value",
                 resolve_cfg({"CYBER_LLAMA_SERVER_KV_CODEC=sk-live-abc"}),
                 "RED:secret-detected",
                 static_cast<int32_t>(skv::StatusCode::SecretDetected));
    check_reject("secret-name",
                 resolve_cfg({"CYBER_LLAMA_SERVER_KV_API_KEY=abc"}),
                 "RED:secret-detected",
                 static_cast<int32_t>(skv::StatusCode::SecretDetected));

    // Profile secrets are rejected without leaking the value into Config/logs.
    const Config profile_secret = resolve_cfg({},
        "codec=shard\napi_key=sk-live-profile-secret\n");
    check_reject("profile-secret", profile_secret, "RED:secret-detected",
                 static_cast<int32_t>(skv::StatusCode::SecretDetected));
    CHECK(config_log_fields(profile_secret).find("sk-live") == std::string::npos);

    // Malformed / duplicate structured profile.
    check_reject("profile-dup",
                 resolve_cfg({}, "codec=shard\ncodec=astr\n"),
                 "RED:duplicate-option",
                 static_cast<int32_t>(skv::StatusCode::DuplicateOption));
    check_reject("profile-missing-stack",
                 resolve_cfg({}, "codec=stack\n"),
                 "NODATA:missing-required",
                 static_cast<int32_t>(skv::StatusCode::MissingRequired));

    // Bounded option-count rejection (65 prefixed entries).
    std::vector<std::string> many;
    for (int i = 0; i < static_cast<int>(skv::kMaxOptionsPerLayer) + 1; ++i) {
        many.push_back("CYBER_LLAMA_SERVER_KV_PINNED=true");
    }
    check_reject("too-many-env", resolve_cfg(many), "RED:over-budget",
                 static_cast<int32_t>(skv::StatusCode::OverBudget));

    // Bounded profile-size and oversized legacy value rejection.
    const std::string huge_profile(cyber_llama::serverkv::kMaxConfigTextBytes + 1u, 'x');
    check_reject("huge-profile",
                 resolve_cfg({"CYBER_LLAMA_SERVER_KV_PROFILE=" + huge_profile}),
                 "RED:over-budget",
                 static_cast<int32_t>(skv::StatusCode::OverBudget));
    const std::string huge_legacy(cyber_llama::serverkv::kMaxOptionValueBytes + 1u, 'a');
    check_reject("huge-legacy",
                 resolve_cfg({"CYBER_LLAMA_KV_CACHE_CODEC=" + huge_legacy}),
                 "RED:over-budget",
                 static_cast<int32_t>(skv::StatusCode::OverBudget));
}

void test_metrics_and_meta_snapshot() {
    const Config def = resolve_cfg({});
    note_config(def);
    CHECK(g_requested.load() == 0);
    CHECK(g_enabled.load() == 0);
    CHECK(g_codec_id.load() == 0);
    CHECK(g_config_valid.load() == 1);
    CHECK(g_config_status_code.load() == 0);
    CHECK(g_config_sha256_present.load() == 1);
    {
        const ConfigMeta meta = config_meta_snapshot();
        CHECK(meta.status == "OK");
        CHECK(meta.typed_codec == "lossless");
        CHECK(meta.sha256 == def.config_sha256);
        CHECK(prom_escape_label(meta.sha256) == meta.sha256);
    }

    const Config shard = resolve_cfg({"CYBER_LLAMA_KV_CACHE_CODEC=shard"});
    note_config(shard);
    CHECK(g_requested.load() == 1);
    CHECK(g_enabled.load() == 1);
    CHECK(g_codec_id.load() == static_cast<int32_t>(Codec::Shard));
    CHECK(g_config_valid.load() == 1);
    CHECK(g_config_sha256_present.load() == 1);
    {
        const ConfigMeta meta = config_meta_snapshot();
        CHECK(meta.typed_codec == "shard");
        CHECK(meta.applied_sources == "env");
        CHECK(meta.sha256 == shard.config_sha256);
    }

    const Config bad = resolve_cfg({"CYBER_LLAMA_SERVER_KV_CODEC=shard",
                                    "CYBER_LLAMA_SERVER_KV_PINNED=off"});
    note_config(bad);
    CHECK(g_requested.load() == 1);
    CHECK(g_enabled.load() == 0);
    CHECK(g_config_valid.load() == 0);
    CHECK(g_config_status_code.load() == static_cast<int32_t>(skv::StatusCode::UnsafeConfig));
    CHECK(g_config_sha256_present.load() == 0);
    {
        const ConfigMeta meta = config_meta_snapshot();
        CHECK(meta.status == "RED:unsafe-config");
        CHECK(meta.sha256.empty());
    }
    note_config(def);
}

void test_process_environment_path() {
    unsetenv("CYBER_LLAMA_KV_CACHE_CODEC");
    unsetenv("CYBER_LLAMA_SERVER_KV_CODEC");
    unsetenv("CYBER_LLAMA_SERVER_KV_PROFILE");

    const Config def = config_from_env();
    CHECK(!def.requested);
    CHECK(def.valid && def.codec == Codec::Lossless);

    setenv("CYBER_LLAMA_KV_CACHE_CODEC", "kvql4", 1);
    const Config legacy = config_from_env();
    CHECK(legacy.requested);
    CHECK(legacy.valid && legacy.codec == Codec::Kvql4);
    CHECK(legacy.config_sha256.size() == 64u);

    unsetenv("CYBER_LLAMA_KV_CACHE_CODEC");
    setenv("CYBER_LLAMA_SERVER_KV_CODEC", "astr", 1);
    setenv("CYBER_LLAMA_SERVER_KV_RANK", "12", 1);
    const Config typed = config_from_env();
    CHECK(typed.requested);
    CHECK(typed.valid && typed.codec == Codec::Astr);
    CHECK(typed.config_canonical.find("rank=12\n") != std::string::npos);

    unsetenv("CYBER_LLAMA_SERVER_KV_CODEC");
    unsetenv("CYBER_LLAMA_SERVER_KV_RANK");
    unsetenv("CYBER_LLAMA_SERVER_KV_PROFILE");
}

} // namespace

int main() {
    test_default_lossless_and_receipt();
    test_legacy_env_codec_matrix();
    test_legacy_unknown_and_secret_rejections();
    test_typed_env_and_digest_compatibility();
    test_precedence_profile_env_request();
    test_invalid_bounds_conflicts_and_secrets();
    test_metrics_and_meta_snapshot();
    test_process_environment_path();

    std::printf("test_server_kv_options_wiring: %d passed, %d failed\n",
                g_tr.passed, g_tr.failed);
    return g_tr.failed == 0 ? 0 : 1;
}
