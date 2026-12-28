// Standalone C++17 unit test for the clean-room deterministic server/request
// KV-compression configuration adapter (R257). Synthetic fixtures only; no
// codec is executed and no model/runtime state is touched.

#include "cyber_llama/server_kv_options.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <string>
#include <utility>
#include <vector>

namespace {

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

using namespace cyber_llama::serverkv;

using EnvVec = std::vector<std::pair<std::string, std::string>>;

void expect_status(const char * label, const KvOptionsResult & r, StatusCode st) {
    CHECK_MSG(r.status == st, std::string(label) + ": status=" + std::to_string(static_cast<int>(r.status)) +
                                  " expected=" + std::to_string(static_cast<int>(st)));
    CHECK_MSG(r.reason == status_reason(st),
              std::string(label) + ": reason='" + r.reason + "' expected='" +
                  status_reason(st) + "'");
    if (st != StatusCode::Ok) {
        CHECK_MSG(r.canonical.empty() && r.sha256.empty(),
                  std::string(label) + ": rejected result must not carry a receipt");
    }
}

KvOptionsResult resolve_req(const std::vector<std::string> & req) {
    return parse_and_resolve("", EnvVec{}, req);
}

void test_sha256_and_names() {
    // FIPS 180-4 known vectors.
    CHECK(sha256_hex("") ==
          "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
    CHECK(sha256_hex(std::string("abc")) ==
          "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
    CHECK(sha256_hex(std::string("abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq")) ==
          "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1");

    CHECK(std::string(codec_name(Codec::None)) == "none");
    CHECK(std::string(codec_name(Codec::Lossless)) == "lossless");
    CHECK(std::string(codec_name(Codec::Ckv2)) == "ckv2");
    CHECK(std::string(codec_name(Codec::Autoencoder)) == "autoencoder");
    CHECK(std::string(codec_name(Codec::Mixed)) == "mixed");
    CHECK(std::string(codec_name(Codec::Stack)) == "stack");
    CHECK(std::string(codec_name(Codec::Rotentropy)) == "rotentropy");
    CHECK(std::string(codec_name(Codec::Mixedprec)) == "mixedprec");

    Codec c = Codec::None;
    CHECK(parse_codec_name("CKV2", c) && c == Codec::Ckv2);
    CHECK(parse_codec_name("mps-lowrank", c) && c == Codec::Mps);
    CHECK(parse_codec_name("kvec-error-compensated", c) && c == Codec::Kvec);
    CHECK(parse_codec_name("kvql-quant-ladder", c) && c == Codec::Kvql);
    CHECK(parse_codec_name("astr-spectral-tensor", c) && c == Codec::Astr);
    CHECK(parse_codec_name("shard-kv", c) && c == Codec::Shard);
    for (const char * name : {"rotentropy", "rot_entropy", "rot-entropy",
                              "kv-rot-entropy", "KV-ROT-ENTROPY",
                              "kv_rot_entropy", "kvre"}) {
        CHECK_MSG(parse_codec_name(name, c) && c == Codec::Rotentropy, name);
    }
    for (const char * name : {"mixedprec", "mixed_prec", "mixed-prec",
                              "mixedprecision", "kv-mixed-precision",
                              "KV-MIXED-PRECISION", "kv_mixed_precision",
                              "kvmp"}) {
        CHECK_MSG(parse_codec_name(name, c) && c == Codec::Mixedprec, name);
    }
    CHECK(parse_codec_name("raw", c) && c == Codec::None);
    CHECK(!parse_codec_name("bogus", c));
    CHECK(codec_is_lossless(Codec::None) && codec_is_lossless(Codec::Ckv2));
    CHECK(codec_is_lossy(Codec::Mps) && codec_is_lossy(Codec::Stack));
    CHECK(codec_is_lossy(Codec::Rotentropy) && codec_is_lossy(Codec::Mixedprec));
    CHECK(codec_in_legacy_policy(Codec::Shard));
    CHECK(codec_in_legacy_policy(Codec::Rotentropy));
    CHECK(codec_in_legacy_policy(Codec::Mixedprec));
    CHECK(!codec_in_legacy_policy(Codec::Lattice));
}

void test_default_and_controls() {
    KvOptionsResult def = resolve_kv_options(nullptr, nullptr, nullptr);
    expect_status("default", def, StatusCode::Ok);
    CHECK(def.applied_sources.empty());
    CHECK(def.config.codec == Codec::Ckv2);
    CHECK(def.config.pinned);
    CHECK(def.config.bits == 0u && def.config.rank == 0u && def.config.block == 0u);
    CHECK(def.config.error_budget == 0.0);
    CHECK(def.canonical.rfind("schema=server_kv_options_v1\n", 0) == 0);
    CHECK(def.canonical.find("codec=ckv2\n") != std::string::npos);
    CHECK(def.sha256.size() == 64u);
    CHECK(def.sha256 ==
          "2b52f1d7881c5a0436b7d7f158076859110371b48884facde2597bf7408178ce");
    std::string reason;
    CHECK(verify_kv_options_receipt(def, &reason) && reason == "OK");

    ResolvedKvConfig def_cfg = default_kv_config();
    CHECK(canonical_config_text(def_cfg) == def.canonical);
    CHECK(config_sha256(def_cfg) == def.sha256);

    MatchedKvControls controls = make_matched_kv_controls();
    CHECK(controls.default_arm.codec == Codec::Ckv2);
    CHECK(controls.no_compression_arm.codec == Codec::None);
    CHECK(controls.no_compression_arm.bits == 0u);
    CHECK(controls.no_compression_arm.rank == 0u);
    CHECK(controls.no_compression_arm.block == 0u);
    CHECK(controls.no_compression_arm.error_budget == 0.0);
    CHECK(!controls.no_compression_arm.fallback);
    CHECK(controls.default_arm.pinned == controls.no_compression_arm.pinned);
    CHECK(controls.default_arm.min_tokens == controls.no_compression_arm.min_tokens);
    CHECK(canonical_config_text(controls.default_arm) !=
          canonical_config_text(controls.no_compression_arm));
    CHECK(config_sha256(controls.default_arm) !=
          config_sha256(controls.no_compression_arm));
    CHECK(config_sha256(controls.default_arm) ==
          "2b52f1d7881c5a0436b7d7f158076859110371b48884facde2597bf7408178ce");
    CHECK(config_sha256(controls.no_compression_arm) ==
          "d4e9fc32bc050cd30452f2a50baade87f187b228380ff44493cced155f108c4c");
    CHECK(validate_resolved_kv_config(controls.default_arm) == StatusCode::Ok);
    CHECK(validate_resolved_kv_config(controls.no_compression_arm) == StatusCode::Ok);

    KvOptionsResult none = resolve_req({"codec=none"});
    expect_status("none-control", none, StatusCode::Ok);
    CHECK(none.canonical == canonical_config_text(no_compression_kv_config()));
}

void test_all_codecs_parse_and_resolve() {
    struct Case {
        const char * codec;
        std::vector<std::string> extra;
    };
    const std::vector<Case> cases = {
        {"none", {}},
        {"lossless", {}},
        {"ckv2", {}},
        {"mps", {"rank=8", "error_budget=0.04", "fallback=off"}},
        {"kvec", {"bits=6", "block=32"}},
        {"kvql", {"bits=6", "block=32"}},
        {"astr", {"rank=12", "bits=4", "block=16", "salience=1.0,2.0"}},
        {"shard", {"rank=8", "bits=4", "block=32", "qjl=on", "qjl_projections=16",
                   "salience=0.5,1.5"}},
        {"lattice", {"bits=6", "block=64"}},
        {"dictionary", {"rank=8", "bits=8"}},
        {"pq", {"bits=4"}},
        {"tt", {"rank=16", "bits=8"}},
        {"autoencoder", {"rank=8", "bits=8"}},
        {"rotentropy", {"bits=6", "block=32"}},
        {"mixedprec", {"block=64"}},
        {"mixed", {"stack=mps,kvec", "bits=8", "rank=8", "block=32"}},
        {"stack", {"stack=mps,shard,lossless", "bits=8", "rank=8", "block=32"}},
    };
    for (const Case & tc : cases) {
        std::vector<std::string> req = {"codec=" + std::string(tc.codec)};
        req.insert(req.end(), tc.extra.begin(), tc.extra.end());
        KvOptionsResult r = parse_and_resolve("", EnvVec{}, req);
        expect_status(tc.codec, r, StatusCode::Ok);
        CHECK_MSG(std::string(codec_name(r.config.codec)) == tc.codec,
                  std::string("codec mismatch for ") + tc.codec);
        std::string reason;
        CHECK_MSG(verify_kv_options_receipt(r, &reason),
                  std::string("receipt verify failed for ") + tc.codec);
    }
    // Stack terminal lossless requires fallback.
    expect_status("stack-terminal-lossless",
                  resolve_req({"codec=stack", "stack=mps,lossless", "fallback=on"}),
                  StatusCode::Ok);
    KvOptionsResult st = resolve_req({"codec=stack", "stack=mps,kvec,lossless"});
    expect_status("stack-default-fallback", st, StatusCode::Ok);
    CHECK(st.config.stack.size() == 3u);
    CHECK(st.config.stack[2] == Codec::Lossless);
    CHECK(st.canonical.find("stack=mps,kvec,lossless") != std::string::npos);
}

void test_new_codec_aliases_defaults_precedence() {
    // Canonical names and R284 aliases resolve to the same typed codec and
    // therefore the same canonical receipt digest.
    KvOptionsResult rot_a = resolve_req({"codec=rotentropy", "bits=6", "block=64"});
    KvOptionsResult rot_b = resolve_req({"codec=kv-rot-entropy", "bits=6", "block=64"});
    KvOptionsResult rot_c = resolve_req({"codec=kv_rot_entropy", "bits=6", "block=64"});
    expect_status("rot-canonical", rot_a, StatusCode::Ok);
    expect_status("rot-alias", rot_b, StatusCode::Ok);
    expect_status("rot-underscore-alias", rot_c, StatusCode::Ok);
    CHECK(rot_a.config.codec == Codec::Rotentropy);
    CHECK(std::string(codec_name(rot_a.config.codec)) == "rotentropy");
    CHECK(rot_a.config.bits == 6u && rot_a.config.block == 64u);
    CHECK(rot_a.config.rank == 0u && rot_a.config.pinned);
    CHECK(rot_a.canonical.find("codec=rotentropy\n") != std::string::npos);
    CHECK(rot_a.canonical.find("bits=6\n") != std::string::npos);
    CHECK(rot_a.canonical.find("block=64\n") != std::string::npos);
    CHECK(rot_b.canonical == rot_a.canonical && rot_b.sha256 == rot_a.sha256);
    CHECK(rot_c.canonical == rot_a.canonical && rot_c.sha256 == rot_a.sha256);
    std::string reason;
    CHECK(verify_kv_options_receipt(rot_a, &reason) && reason == "OK");

    KvOptionsResult mp_a = resolve_req({"codec=mixedprec", "block=128"});
    KvOptionsResult mp_b = resolve_req({"codec=kv-mixed-precision", "block=128"});
    KvOptionsResult mp_c = resolve_req({"codec=kv_mixed_precision", "block=128"});
    expect_status("mixedprec-canonical", mp_a, StatusCode::Ok);
    expect_status("mixedprec-alias", mp_b, StatusCode::Ok);
    expect_status("mixedprec-underscore-alias", mp_c, StatusCode::Ok);
    CHECK(mp_a.config.codec == Codec::Mixedprec);
    CHECK(std::string(codec_name(mp_a.config.codec)) == "mixedprec");
    CHECK(mp_a.config.bits == 0u && mp_a.config.rank == 0u);
    CHECK(mp_a.config.block == 128u);
    CHECK(mp_a.canonical.find("codec=mixedprec\n") != std::string::npos);
    CHECK(mp_a.canonical.find("block=128\n") != std::string::npos);
    CHECK(mp_b.canonical == mp_a.canonical && mp_b.sha256 == mp_a.sha256);
    CHECK(mp_c.canonical == mp_a.canonical && mp_c.sha256 == mp_a.sha256);
    CHECK(verify_kv_options_receipt(mp_a, &reason) && reason == "OK");
    CHECK(rot_a.sha256 != mp_a.sha256);

    // Codec defaults.
    KvOptionsResult rot_def = resolve_req({"codec=kv-rot-entropy"});
    expect_status("rot-default", rot_def, StatusCode::Ok);
    CHECK(rot_def.config.codec == Codec::Rotentropy);
    CHECK(rot_def.config.bits == 8u && rot_def.config.block == 32u);
    CHECK(rot_def.config.rank == 0u);
    CHECK(rot_def.config.error_budget == 0.05);
    CHECK(!rot_def.config.fallback);
    CHECK(rot_def.config.pinned);
    KvOptionsResult mp_def = resolve_req({"codec=kv-mixed-precision"});
    expect_status("mixedprec-default", mp_def, StatusCode::Ok);
    CHECK(mp_def.config.codec == Codec::Mixedprec);
    CHECK(mp_def.config.bits == 0u && mp_def.config.rank == 0u);
    CHECK(mp_def.config.block == 64u);
    CHECK(mp_def.config.error_budget == 0.05);
    CHECK(!mp_def.config.fallback);
    CHECK(mp_def.config.pinned);

    // Explicit codec-neutral zero values are accepted for the new arms.
    KvOptionsResult rot_zero = resolve_req({"codec=rotentropy", "rank=0", "block=0"});
    expect_status("rot-explicit-zero", rot_zero, StatusCode::Ok);
    CHECK(rot_zero.config.rank == 0u && rot_zero.config.block == 0u);
    KvOptionsResult mp_zero = resolve_req({"codec=mixedprec", "bits=0", "rank=0",
                                           "block=0"});
    expect_status("mixedprec-explicit-zero", mp_zero, StatusCode::Ok);
    CHECK(mp_zero.config.bits == 0u && mp_zero.config.rank == 0u &&
          mp_zero.config.block == 0u);

    // Env and structured profiles parse both canonical names and aliases.
    const EnvVec env_rot = {
        {"CYBER_LLAMA_SERVER_KV_CODEC", "kv-rot-entropy"},
        {"CYBER_LLAMA_SERVER_KV_BITS", "6"},
        {"CYBER_LLAMA_SERVER_KV_BLOCK", "64"},
        {"CYBER_LLAMA_SERVER_KV_ERROR_BUDGET", "0.04"},
    };
    KvOptionsResult er = parse_and_resolve("", env_rot, {});
    expect_status("rot-env", er, StatusCode::Ok);
    CHECK(er.config.codec == Codec::Rotentropy);
    CHECK(er.config.bits == 6u && er.config.block == 64u);
    CHECK(er.config.error_budget == 0.04);
    CHECK(er.applied_sources.size() == 1u && er.applied_sources[0] == "env");

    KvOptionsResult gj = parse_and_resolve(
        "{\"codec\":\"kv-mixed-precision\",\"block\":64,\"error_budget\":0.05}",
        EnvVec{}, {});
    expect_status("mixedprec-json", gj, StatusCode::Ok);
    CHECK(gj.config.codec == Codec::Mixedprec && gj.config.block == 64u);
    CHECK(gj.applied_sources.size() == 1u && gj.applied_sources[0] == "profile");

    // Precedence default < profile < env < request.
    const std::string profile =
        "codec=mixedprec\n"
        "block=32\n"
        "error_budget=0.04\n"
        "min_dim=64\n";
    const EnvVec env = {
        {"CYBER_LLAMA_SERVER_KV_CODEC", "kv-rot-entropy"},
        {"CYBER_LLAMA_SERVER_KV_BITS", "6"},
        {"CYBER_LLAMA_SERVER_KV_BLOCK", "64"},
        {"CYBER_LLAMA_SERVER_KV_ERROR_BUDGET", "0.03"},
        {"CYBER_LLAMA_SERVER_KV_FALLBACK", "on"},
    };
    const std::vector<std::string> req = {"bits=4", "block=128", "min-tokens=8"};
    KvOptionsResult pr = parse_and_resolve(profile, EnvVec{}, {});
    expect_status("new-profile-only", pr, StatusCode::Ok);
    CHECK(pr.config.codec == Codec::Mixedprec);
    CHECK(pr.config.block == 32u && pr.config.min_dim == 64u);
    KvOptionsResult rr = parse_and_resolve(profile, env, req);
    expect_status("new-profile-env-request", rr, StatusCode::Ok);
    CHECK(rr.config.codec == Codec::Rotentropy);
    CHECK(rr.config.bits == 4u);        // request beats env
    CHECK(rr.config.block == 128u);     // request beats env/profile
    CHECK(rr.config.error_budget == 0.03); // env beats profile
    CHECK(rr.config.fallback);          // env
    CHECK(rr.config.min_dim == 64u);    // profile beats default
    CHECK(rr.config.min_tokens == 8u);  // request beats default
    CHECK(rr.applied_sources.size() == 3u);
    CHECK(rr.applied_sources[0] == "profile");
    CHECK(rr.applied_sources[1] == "env");
    CHECK(rr.applied_sources[2] == "request");
    CHECK(rr.canonical.find("codec=rotentropy\n") != std::string::npos);

    // Same final config reached via one request layer (canonical alias)
    // yields the same content-addressed digest.
    KvOptionsResult alt = parse_and_resolve(
        "", EnvVec{},
        {"codec=kv-rot-entropy", "bits=4", "block=128", "error_budget=0.03",
         "fallback=on", "min_dim=64", "min_tokens=8"});
    expect_status("new-precedence-alt", alt, StatusCode::Ok);
    CHECK(alt.canonical == rr.canonical && alt.sha256 == rr.sha256);

    // New lossy arms may participate in composite mixed/stack lists.
    expect_status("new-in-mixed",
                  resolve_req({"codec=mixed", "stack=rotentropy,mixedprec"}),
                  StatusCode::Ok);
    KvOptionsResult st = resolve_req({"codec=stack",
                                      "stack=rotentropy,mixedprec,lossless",
                                      "fallback=on"});
    expect_status("new-in-stack", st, StatusCode::Ok);
    CHECK(st.config.stack.size() == 3u);
    CHECK(st.config.stack[0] == Codec::Rotentropy);
    CHECK(st.config.stack[1] == Codec::Mixedprec);
    CHECK(st.canonical.find("stack=rotentropy,mixedprec,lossless") !=
          std::string::npos);

    // New arms are distinct from the matched default/no-compression controls.
    MatchedKvControls controls = make_matched_kv_controls();
    CHECK(config_sha256(rot_def.config) != config_sha256(controls.default_arm));
    CHECK(config_sha256(rot_def.config) != config_sha256(controls.no_compression_arm));
    CHECK(config_sha256(mp_def.config) != config_sha256(controls.default_arm));
    CHECK(config_sha256(mp_def.config) != config_sha256(controls.no_compression_arm));
}

void test_typed_and_structured_parsing() {
    ParseResult p = parse_typed_options(
        {"--codec=mps", "rank=16", "error-budget=0.03", "fallback=on", "pinned=true"});
    CHECK(p.ok() && p.options.codec.has_value() && *p.options.codec == "mps");
    CHECK(p.options.rank.has_value() && *p.options.rank == 16u);
    CHECK(p.options.error_budget.has_value() && *p.options.error_budget == 0.03);
    CHECK(p.options.fallback.has_value() && *p.options.fallback);
    KvOptionsResult r = resolve_kv_options(nullptr, nullptr, &p.options);
    expect_status("typed-mps", r, StatusCode::Ok);
    CHECK(r.config.codec == Codec::Mps);
    CHECK(r.config.rank == 16u);
    CHECK(r.config.error_budget == 0.03);
    CHECK(r.config.fallback);
    CHECK(r.config.pinned);

    LegacyKvPolicyDescriptor d = to_legacy_policy_descriptor(r.config);
    CHECK(d.supported && d.codec == "mps-lowrank");
    CHECK(d.mps_max_rank == 16u);
    CHECK(d.mps_max_rel_error == 0.03);
    CHECK(d.mps_lossless_fallback && d.fallback_to_ckv2);
    CHECK(d.max_relative_error == 0.03);
    CHECK(d.rank_policy_max_rank == 32u);
    CHECK(d.min_tokens == 1u && d.min_dim == 1u);

    // Structured key=value / colon syntax with comments and blank lines.
    const std::string profile =
        "# server KV profile\n"
        "\n"
        "codec: mps\n"
        "rank = 8\n"
        "error-budget: 0.04  # tight budget\n"
        "min_tokens: 4\n";
    ParseResult sp = parse_structured_config(profile);
    CHECK(sp.ok());
    CHECK(sp.options.rank.has_value() && *sp.options.rank == 8u);
    CHECK(sp.options.min_tokens.has_value() && *sp.options.min_tokens == 4u);

    // Flat JSON structured config.
    const std::string json =
        "{\n"
        "  \"codec\": \"shard\",\n"
        "  \"rank\": 8,\n"
        "  \"block\": 32,\n"
        "  \"qjl\": true,\n"
        "  \"qjl_projections\": 16,\n"
        "  \"error_budget\": 0.05,\n"
        "  \"fallback\": true,\n"
        "  \"pinned\": true,\n"
        "  \"salience\": [0.5, 1.5, 2.0]\n"
        "}\n";
    KvOptionsResult jr = parse_and_resolve(json, EnvVec{}, {});
    expect_status("json-shard", jr, StatusCode::Ok);
    CHECK(jr.config.codec == Codec::Shard);
    CHECK(jr.config.use_qjl && jr.config.qjl_projections == 16u);
    CHECK(jr.config.salience.size() == 3u);
    CHECK(jr.config.salience[1] == 1.5f);
    CHECK(jr.applied_sources.size() == 1u && jr.applied_sources[0] == "profile");

    LegacyKvPolicyDescriptor sd = to_legacy_policy_descriptor(jr.config);
    CHECK(sd.supported && sd.codec == "shard-kv");
    CHECK(sd.shard_use_qjl && sd.shard_qjl_projections == 16u);
    CHECK(sd.shard_max_rank == 8u && sd.shard_group_size == 32u);
    CHECK(sd.shard_target_residual_bits == 4.0);
    CHECK(sd.salience.size() == 3u);
    CHECK(sd.max_relative_error == 0.05);

    // JSON empty array is a valid explicit clear.
    KvOptionsResult clear = parse_and_resolve("{\"codec\":\"astr\",\"salience\":[]}", EnvVec{}, {});
    expect_status("json-empty-salience", clear, StatusCode::Ok);
    CHECK(clear.config.salience.empty());

    // Quoted key/value JSON form and envp filtering.
    const char * envp[] = {
        "PATH=/usr/bin",
        "CYBER_LLAMA_SERVER_KV_CODEC=mps",
        "CYBER_LLAMA_SERVER_KV_RANK=12",
        "CYBER_LLAMA_MPS_KV=1",
        nullptr,
    };
    KvOptionsResult er = parse_and_resolve_envp("", envp, {});
    expect_status("envp-mps", er, StatusCode::Ok);
    CHECK(er.config.codec == Codec::Mps && er.config.rank == 12u);
    CHECK(er.applied_sources.size() == 1u && er.applied_sources[0] == "env");
    KvOptionsResult null_env = parse_and_resolve_envp("", nullptr, {});
    expect_status("envp-null", null_env, StatusCode::Ok);
    CHECK(null_env.config.codec == Codec::Ckv2);
}

void test_precedence_layers() {
    const std::string profile =
        "codec=mps\n"
        "rank=8\n"
        "error_budget=0.04\n"
        "min_dim=64\n";
    const EnvVec env = {
        {"CYBER_LLAMA_SERVER_KV_CODEC", "shard"},
        {"CYBER_LLAMA_SERVER_KV_BITS", "4"},
        {"CYBER_LLAMA_SERVER_KV_BLOCK", "64"},
        {"CYBER_LLAMA_SERVER_KV_FALLBACK", "1"},
        {"CYBER_LLAMA_SERVER_KV_ERROR_BUDGET", "0.03"},
    };
    const std::vector<std::string> req = {"--bits=6", "min-tokens=8"};

    KvOptionsResult pr = parse_and_resolve(profile, EnvVec{}, {});
    expect_status("profile-only", pr, StatusCode::Ok);
    CHECK(pr.config.codec == Codec::Mps && pr.config.rank == 8u);
    CHECK(pr.config.min_dim == 64u);
    CHECK(pr.applied_sources.size() == 1u && pr.applied_sources[0] == "profile");

    KvOptionsResult er = parse_and_resolve(profile, env, {});
    expect_status("profile-env", er, StatusCode::Ok);
    CHECK(er.config.codec == Codec::Shard);
    CHECK(er.config.bits == 4u && er.config.block == 64u);
    CHECK(er.config.error_budget == 0.03);
    CHECK(er.config.fallback);
    CHECK(er.config.rank == 8u);        // inherited from profile
    CHECK(er.config.min_dim == 64u);    // inherited from profile
    CHECK(er.applied_sources.size() == 2u);
    CHECK(er.applied_sources[0] == "profile" && er.applied_sources[1] == "env");

    KvOptionsResult rr = parse_and_resolve(profile, env, req);
    expect_status("profile-env-request", rr, StatusCode::Ok);
    CHECK(rr.config.codec == Codec::Shard);
    CHECK(rr.config.bits == 6u);           // request overrides env
    CHECK(rr.config.block == 64u);         // env beats default
    CHECK(rr.config.error_budget == 0.03); // env overrides profile
    CHECK(rr.config.min_tokens == 8u);     // request beats default
    CHECK(rr.config.min_dim == 64u);       // profile beats default
    CHECK(rr.config.rank == 8u);           // profile
    CHECK(rr.applied_sources.size() == 3u);
    CHECK(rr.applied_sources[0] == "profile");
    CHECK(rr.applied_sources[1] == "env");
    CHECK(rr.applied_sources[2] == "request");

    // Same final config reached via different layer placements gives the same
    // canonical digest (receipt is config-content addressed).
    KvOptionsResult alt = parse_and_resolve(
        "", EnvVec{}, {"codec=shard", "bits=6", "block=64", "error_budget=0.03",
                       "fallback=on", "rank=8", "min_dim=64", "min_tokens=8"});
    expect_status("precedence-alt", alt, StatusCode::Ok);
    CHECK(alt.canonical == rr.canonical);
    CHECK(alt.sha256 == rr.sha256);

    // Range validation happens after merging: an invalid lower-layer value is
    // overridden by a valid request value.
    RawKvOptions low;
    low.codec = "kvec";
    low.bits = 1u;
    RawKvOptions high;
    high.bits = 8u;
    KvOptionsResult merged = resolve_kv_options(&low, nullptr, &high);
    expect_status("merge-overrides-range", merged, StatusCode::Ok);
    CHECK(merged.config.bits == 8u);
    KvOptionsResult low_only = resolve_kv_options(&low, nullptr, nullptr);
    expect_status("low-range-rejected", low_only, StatusCode::OutOfRange);
}

void test_env_injection_and_secrets() {
    struct BadEnv {
        const char * label;
        std::string name;
        std::string value;
        StatusCode expected;
    };
    const std::vector<BadEnv> bad = {
        {"env-semicolon", "CYBER_LLAMA_SERVER_KV_CODEC", "mps;rm -rf /", StatusCode::EnvInjection},
        {"env-subshell", "CYBER_LLAMA_SERVER_KV_CODEC", "$(id)", StatusCode::EnvInjection},
        {"env-backtick", "CYBER_LLAMA_SERVER_KV_CODEC", "`id`", StatusCode::EnvInjection},
        {"env-newline", "CYBER_LLAMA_SERVER_KV_CODEC", "mps\nCODEC=kvql", StatusCode::EnvInjection},
        {"env-pipe", "CYBER_LLAMA_SERVER_KV_CODEC", "mps|cat", StatusCode::EnvInjection},
        {"env-amp", "CYBER_LLAMA_SERVER_KV_CODEC", "mps&", StatusCode::EnvInjection},
        {"env-bad-name", "CYBER_LLAMA_SERVER_KV_COD-EC", "mps", StatusCode::EnvInjection},
        {"env-bad-name2", "CYBER_LLAMA_SERVER_KV_CODEC ", "mps", StatusCode::EnvInjection},
        {"env-empty-name", "CYBER_LLAMA_SERVER_KV_", "mps", StatusCode::EnvInjection},
        {"env-unknown", "CYBER_LLAMA_SERVER_KV_BOGUS", "1", StatusCode::UnknownOption},
        {"env-secret-name", "CYBER_LLAMA_SERVER_KV_API_KEY", "sk-live-abc", StatusCode::SecretDetected},
        {"env-secret-name2", "CYBER_LLAMA_SERVER_KV_TOKEN", "abc", StatusCode::SecretDetected},
        {"env-secret-value", "CYBER_LLAMA_SERVER_KV_CODEC", "sk-live-abc", StatusCode::SecretDetected},
        {"env-secret-value2", "CYBER_LLAMA_SERVER_KV_CODEC", "ghp_123456", StatusCode::SecretDetected},
    };
    for (const BadEnv & tc : bad) {
        EnvVec env = {{tc.name, tc.value}};
        ParseResult pr = parse_env_options(env);
        CHECK_MSG(pr.status == tc.expected,
                  std::string(tc.label) + ": got " + pr.reason +
                      " expected " + status_reason(tc.expected));
        KvOptionsResult r = parse_and_resolve("", env, {});
        expect_status(tc.label, r, tc.expected);
    }
    // Unprefixed variables are ignored even if they look secret-ish.
    ParseResult ignore = parse_env_options({{"OPENAI_API_KEY", "sk-live-abc"},
                                            {"CYBER_LLAMA_MPS_KV", "1"}});
    CHECK(ignore.ok() && !ignore.options.has_any());

    // Typed/structured secrets.
    expect_status("typed-secret-key", resolve_req({"api_key=sk-live-abc"}),
                  StatusCode::SecretDetected);
    expect_status("typed-secret-value", resolve_req({"codec=sk-live-abc"}),
                  StatusCode::SecretDetected);
    expect_status("typed-secret-password", resolve_req({"password=hunter2"}),
                  StatusCode::SecretDetected);
    KvOptionsResult ss = parse_and_resolve("codec: kvql\napi_key: abc123\n", EnvVec{}, {});
    expect_status("structured-secret-key", ss, StatusCode::SecretDetected);
    KvOptionsResult sv = parse_and_resolve("codec=ghp_abcdef\n", EnvVec{}, {});
    expect_status("structured-secret-value", sv, StatusCode::SecretDetected);
    KvOptionsResult js = parse_and_resolve("{\"codec\":\"sk-live-abc\"}", EnvVec{}, {});
    expect_status("json-secret-value", js, StatusCode::SecretDetected);
    // Synthesized raw options API secret check.
    RawKvOptions raw;
    raw.codec = "sk-live-abc";
    KvOptionsResult raw_secret = resolve_kv_options(nullptr, nullptr, &raw);
    expect_status("raw-secret", raw_secret, StatusCode::SecretDetected);

    // New codec aliases still reject secret keys/values everywhere.
    expect_status("new-codec-secret-key",
                  resolve_req({"codec=kv-rot-entropy", "api_key=sk-live-abc"}),
                  StatusCode::SecretDetected);
    KvOptionsResult new_profile_secret = parse_and_resolve(
        "codec: kv-mixed-precision\nsecret: hunter2\n", EnvVec{}, {});
    expect_status("new-profile-secret", new_profile_secret,
                  StatusCode::SecretDetected);
    EnvVec new_env_secret = {
        {"CYBER_LLAMA_SERVER_KV_CODEC", "kv-mixed-precision"},
        {"CYBER_LLAMA_SERVER_KV_API_KEY", "sk-live-abc"},
    };
    expect_status("new-env-secret", parse_and_resolve("", new_env_secret, {}),
                  StatusCode::SecretDetected);
    // Quiet-policy/unsafe keys are not part of this surface and fail closed.
    expect_status("new-quiet-option-unknown",
                  resolve_req({"codec=mixedprec", "quiet_hours_policy=override"}),
                  StatusCode::UnknownOption);
}

void test_malformed_invalid_ranges() {
    expect_status("typed-no-eq", resolve_req({"codec"}),
                  StatusCode::MalformedConfig);
    expect_status("typed-empty", resolve_req({""}),
                  StatusCode::MalformedConfig);
    expect_status("typed-unknown", resolve_req({"bogus=1"}),
                  StatusCode::UnknownOption);
    expect_status("typed-dup", resolve_req({"codec=mps", "codec=kvec"}),
                  StatusCode::DuplicateOption);
    expect_status("typed-alias-dup", resolve_req({"block=32", "block_size=64"}),
                  StatusCode::DuplicateOption);
    expect_status("typed-unknown-codec", resolve_req({"codec=no_such_codec"}),
                  StatusCode::UnsupportedCodec);
    expect_status("typed-invalid-bool", resolve_req({"codec=mps", "fallback=maybe"}),
                  StatusCode::InvalidValue);
    expect_status("typed-invalid-bits", resolve_req({"codec=kvec", "bits=abc"}),
                  StatusCode::InvalidValue);
    expect_status("typed-negative-bits", resolve_req({"codec=kvec", "bits=-1"}),
                  StatusCode::OutOfRange);
    expect_status("typed-nan-budget", resolve_req({"codec=mps", "error_budget=nan"}),
                  StatusCode::NonFinite);
    expect_status("typed-inf-ratio", resolve_req({"min_compression_ratio=inf"}),
                  StatusCode::NonFinite);
    expect_status("typed-empty-codec", resolve_req({"codec="}),
                  StatusCode::InvalidValue);

    expect_status("structured-dup",
                  parse_and_resolve("codec=mps\ncodec=kvec\n", EnvVec{}, {}),
                  StatusCode::DuplicateOption);
    expect_status("structured-malformed",
                  parse_and_resolve("codec mps\n", EnvVec{}, {}),
                  StatusCode::MalformedConfig);
    expect_status("structured-nul",
                  parse_and_resolve(std::string("codec=mps\0\n", 11), EnvVec{}, {}),
                  StatusCode::MalformedConfig);
    expect_status("json-malformed-trailing-comma",
                  parse_and_resolve("{\"codec\":\"mps\",}", EnvVec{}, {}),
                  StatusCode::MalformedConfig);
    expect_status("json-malformed-nested",
                  parse_and_resolve("{\"codec\":{\"x\":1}}", EnvVec{}, {}),
                  StatusCode::MalformedConfig);
    expect_status("json-malformed-null",
                  parse_and_resolve("{\"codec\":null}", EnvVec{}, {}),
                  StatusCode::MalformedConfig);
    expect_status("json-duplicate-key",
                  parse_and_resolve("{\"codec\":\"mps\",\"codec\":\"shard\"}", EnvVec{}, {}),
                  StatusCode::DuplicateOption);

    // Too many options / oversized text.
    std::vector<std::string> many(static_cast<size_t>(kMaxOptionsPerLayer) + 1u, "pinned=true");
    expect_status("too-many-options", resolve_req(many), StatusCode::OverBudget);
    std::string huge = "#";
    huge.append(kMaxConfigTextBytes + 1u, 'x');
    KvOptionsResult huge_r = parse_and_resolve(huge, EnvVec{}, {});
    expect_status("huge-structured", huge_r, StatusCode::OverBudget);
    expect_status("long-value", resolve_req({"codec=" + std::string(300, 'a')}),
                  StatusCode::OverBudget);

    // Bounded ranges.
    expect_status("bits-low", resolve_req({"codec=kvec", "bits=1"}), StatusCode::OutOfRange);
    expect_status("bits-high", resolve_req({"codec=kvec", "bits=17"}), StatusCode::OverBudget);
    expect_status("rank-zero", resolve_req({"codec=mps", "rank=0"}), StatusCode::OutOfRange);
    expect_status("rank-high", resolve_req({"codec=mps", "rank=2000"}), StatusCode::OverBudget);
    expect_status("block-zero", resolve_req({"codec=kvec", "block=0"}), StatusCode::OutOfRange);
    expect_status("block-high", resolve_req({"codec=kvec", "block=8192"}), StatusCode::OverBudget);
    expect_status("budget-high", resolve_req({"codec=mps", "error_budget=0.5"}),
                  StatusCode::OverBudget);
    expect_status("budget-negative", resolve_req({"codec=mps", "error_budget=-0.1"}),
                  StatusCode::OutOfRange);
    expect_status("ratio-low", resolve_req({"min_compression_ratio=0.9"}),
                  StatusCode::OutOfRange);
    expect_status("ratio-high", resolve_req({"min_compression_ratio=2000000"}),
                  StatusCode::OverBudget);
    expect_status("min-tokens-zero", resolve_req({"min_tokens=0"}), StatusCode::OutOfRange);
    expect_status("min-tokens-high", resolve_req({"min_tokens=2000000"}),
                  StatusCode::OverBudget);
    expect_status("min-dim-zero", resolve_req({"min_dim=0"}), StatusCode::OutOfRange);
    expect_status("qjl-high", resolve_req({"codec=shard", "qjl=on", "qjl_projections=300"}),
                  StatusCode::OverBudget);

    // Raw API NaN / negative salience / count over budget.
    RawKvOptions raw;
    raw.codec = "astr";
    raw.error_budget = std::numeric_limits<double>::quiet_NaN();
    expect_status("raw-nan-budget", resolve_kv_options(nullptr, nullptr, &raw),
                  StatusCode::NonFinite);
    raw.error_budget = std::numeric_limits<double>::infinity();
    expect_status("raw-inf-budget", resolve_kv_options(nullptr, nullptr, &raw),
                  StatusCode::NonFinite);
    RawKvOptions raw_sal;
    raw_sal.codec = "astr";
    raw_sal.salience = std::vector<float>{1.0f, -2.0f};
    expect_status("raw-negative-salience", resolve_kv_options(nullptr, nullptr, &raw_sal),
                  StatusCode::OutOfRange);
    raw_sal.salience = std::vector<float>{1.0f, std::numeric_limits<float>::quiet_NaN()};
    expect_status("raw-nan-salience", resolve_kv_options(nullptr, nullptr, &raw_sal),
                  StatusCode::NonFinite);
    RawKvOptions raw_many_sal;
    raw_many_sal.codec = "astr";
    raw_many_sal.salience = std::vector<float>(
        static_cast<size_t>(kMaxSalienceEntries) + 1u, 1.0f);
    expect_status("raw-salience-count", resolve_kv_options(nullptr, nullptr, &raw_many_sal),
                  StatusCode::OverBudget);
    RawKvOptions raw_min;
    raw_min.min_compression_ratio = 0.5;
    expect_status("raw-ratio-low", resolve_kv_options(nullptr, nullptr, &raw_min),
                  StatusCode::OutOfRange);
}

void test_conflicts_and_unsafe() {
    // Codec/option conflicts.
    expect_status("mps-bits", resolve_req({"codec=mps", "bits=8"}), StatusCode::Conflict);
    expect_status("mps-block", resolve_req({"codec=mps", "block=32"}), StatusCode::Conflict);
    expect_status("kvec-rank", resolve_req({"codec=kvec", "rank=8"}), StatusCode::Conflict);
    expect_status("kvql-qjl", resolve_req({"codec=kvql", "qjl=on"}), StatusCode::Conflict);
    expect_status("shard-qjl-off-proj",
                  resolve_req({"codec=shard", "qjl=off", "qjl_projections=8"}),
                  StatusCode::Conflict);
    expect_status("shard-qjl-on-zero",
                  resolve_req({"codec=shard", "qjl=on", "qjl_projections=0"}),
                  StatusCode::Conflict);
    expect_status("none-bits", resolve_req({"codec=none", "bits=8"}), StatusCode::Conflict);
    expect_status("none-fallback", resolve_req({"codec=none", "fallback=on"}),
                  StatusCode::Conflict);
    expect_status("none-budget", resolve_req({"codec=none", "error_budget=0.01"}),
                  StatusCode::Conflict);
    expect_status("none-salience", resolve_req({"codec=none", "salience=1"}),
                  StatusCode::Conflict);
    expect_status("mps-stack", resolve_req({"codec=mps", "stack=mps,kvec"}),
                  StatusCode::Conflict);
    expect_status("mps-rank-adaptive-ok",
                  resolve_req({"codec=mps", "rank=12", "rank_adaptive=on"}),
                  StatusCode::Ok);
    expect_status("shard-rank-adaptive",
                  resolve_req({"codec=shard", "rank_adaptive=on"}), StatusCode::Conflict);
    expect_status("mps-salience", resolve_req({"codec=mps", "salience=1,2"}),
                  StatusCode::Conflict);
    expect_status("astr-qjl", resolve_req({"codec=astr", "qjl=on"}), StatusCode::Conflict);
    expect_status("lattice-rank", resolve_req({"codec=lattice", "rank=8"}),
                  StatusCode::Conflict);
    expect_status("dict-block", resolve_req({"codec=dictionary", "block=32"}),
                  StatusCode::Conflict);
    expect_status("pq-rank", resolve_req({"codec=pq", "rank=8"}), StatusCode::Conflict);
    expect_status("tt-block", resolve_req({"codec=tt", "block=32"}), StatusCode::Conflict);
    expect_status("ae-block", resolve_req({"codec=autoencoder", "block=32"}),
                  StatusCode::Conflict);
    expect_status("rot-rank", resolve_req({"codec=rotentropy", "rank=8"}),
                  StatusCode::Conflict);
    expect_status("rot-salience", resolve_req({"codec=rotentropy", "salience=1,2"}),
                  StatusCode::Conflict);
    expect_status("rot-qjl", resolve_req({"codec=rotentropy", "qjl=on"}),
                  StatusCode::Conflict);
    expect_status("rot-stack", resolve_req({"codec=rotentropy", "stack=rotentropy,kvec"}),
                  StatusCode::Conflict);
    expect_status("rot-rank-adaptive",
                  resolve_req({"codec=rotentropy", "rank_adaptive=on"}),
                  StatusCode::Conflict);
    expect_status("mixedprec-bits", resolve_req({"codec=mixedprec", "bits=8"}),
                  StatusCode::Conflict);
    expect_status("mixedprec-rank", resolve_req({"codec=mixedprec", "rank=4"}),
                  StatusCode::Conflict);
    expect_status("mixedprec-salience",
                  resolve_req({"codec=mixedprec", "salience=1"}),
                  StatusCode::Conflict);
    expect_status("mixedprec-qjl", resolve_req({"codec=mixedprec", "qjl=on"}),
                  StatusCode::Conflict);
    expect_status("mixedprec-stack",
                  resolve_req({"codec=mixedprec", "stack=mixedprec,kvec"}),
                  StatusCode::Conflict);
    expect_status("mixedprec-rank-adaptive",
                  resolve_req({"codec=mixedprec", "rank_adaptive=on"}),
                  StatusCode::Conflict);

    // Codec-specific bounds / combinations.
    expect_status("astr-bits", resolve_req({"codec=astr", "bits=10"}), StatusCode::OutOfRange);
    expect_status("astr-rank", resolve_req({"codec=astr", "rank=65"}), StatusCode::OutOfRange);
    expect_status("astr-block", resolve_req({"codec=astr", "block=24"}), StatusCode::OutOfRange);
    expect_status("shard-bits", resolve_req({"codec=shard", "bits=13"}), StatusCode::OutOfRange);
    expect_status("shard-rank", resolve_req({"codec=shard", "rank=65"}), StatusCode::OutOfRange);
    expect_status("kvql-block-pow2", resolve_req({"codec=kvql", "block=24"}),
                  StatusCode::UnsupportedCombination);
    expect_status("lattice-block-pow2", resolve_req({"codec=lattice", "block=24"}),
                  StatusCode::UnsupportedCombination);
    expect_status("lattice-block-mult8", resolve_req({"codec=lattice", "block=16"}),
                  StatusCode::Ok);
    expect_status("dict-bits", resolve_req({"codec=dictionary", "bits=13"}),
                  StatusCode::OutOfRange);
    expect_status("dict-rank", resolve_req({"codec=dictionary", "rank=33"}),
                  StatusCode::OutOfRange);
    expect_status("pq-bits", resolve_req({"codec=pq", "bits=9"}), StatusCode::OutOfRange);
    expect_status("tt-bits", resolve_req({"codec=tt", "bits=4"}), StatusCode::OutOfRange);
    expect_status("ae-bits", resolve_req({"codec=autoencoder", "bits=5"}),
                  StatusCode::OutOfRange);

    // KVRE (R235/R284): bits 2..8, block 0 or pow2 2..4096, rank must be 0.
    expect_status("rot-bits-low", resolve_req({"codec=rotentropy", "bits=1"}),
                  StatusCode::OutOfRange);
    expect_status("rot-bits-high", resolve_req({"codec=rotentropy", "bits=9"}),
                  StatusCode::OutOfRange);
    expect_status("rot-bits-generic-high", resolve_req({"codec=rotentropy", "bits=17"}),
                  StatusCode::OverBudget);
    expect_status("rot-block-low", resolve_req({"codec=rotentropy", "block=1"}),
                  StatusCode::OutOfRange);
    expect_status("rot-block-pow2", resolve_req({"codec=rotentropy", "block=24"}),
                  StatusCode::UnsupportedCombination);
    expect_status("rot-block-high", resolve_req({"codec=rotentropy", "block=8192"}),
                  StatusCode::OverBudget);
    expect_status("rot-bits-min-ok", resolve_req({"codec=rotentropy", "bits=2", "block=2"}),
                  StatusCode::Ok);
    expect_status("rot-bits-max-ok",
                  resolve_req({"codec=rotentropy", "bits=8", "block=4096"}),
                  StatusCode::Ok);
    expect_status("rot-block-zero-ok",
                  resolve_req({"codec=rotentropy", "block=0"}), StatusCode::Ok);
    expect_status("rot-rank-zero-ok",
                  resolve_req({"codec=rotentropy", "rank=0"}), StatusCode::Ok);

    // KVMP (R255/R284): bits 0, rank 0, block 0 or pow2 8..4096.
    expect_status("mixedprec-bits-zero-ok",
                  resolve_req({"codec=mixedprec", "bits=0"}), StatusCode::Ok);
    expect_status("mixedprec-block-low",
                  resolve_req({"codec=mixedprec", "block=4"}),
                  StatusCode::OutOfRange);
    expect_status("mixedprec-block-7",
                  resolve_req({"codec=mixedprec", "block=7"}),
                  StatusCode::OutOfRange);
    expect_status("mixedprec-block-pow2-12",
                  resolve_req({"codec=mixedprec", "block=12"}),
                  StatusCode::UnsupportedCombination);
    expect_status("mixedprec-block-pow2-48",
                  resolve_req({"codec=mixedprec", "block=48"}),
                  StatusCode::UnsupportedCombination);
    expect_status("mixedprec-block-high",
                  resolve_req({"codec=mixedprec", "block=8192"}),
                  StatusCode::OverBudget);
    expect_status("mixedprec-block-min-ok",
                  resolve_req({"codec=mixedprec", "block=8"}), StatusCode::Ok);
    expect_status("mixedprec-block-max-ok",
                  resolve_req({"codec=mixedprec", "block=4096"}), StatusCode::Ok);
    expect_status("mixedprec-block-zero-ok",
                  resolve_req({"codec=mixedprec", "block=0"}), StatusCode::Ok);
    expect_status("mixedprec-rank-zero-ok",
                  resolve_req({"codec=mixedprec", "rank=0"}), StatusCode::Ok);

    // Composite stack rules.
    expect_status("mixed-missing-stack", resolve_req({"codec=mixed"}),
                  StatusCode::Conflict);
    expect_status("stack-missing-stack", resolve_req({"codec=stack"}),
                  StatusCode::MissingRequired);
    expect_status("mixed-one", resolve_req({"codec=mixed", "stack=mps"}),
                  StatusCode::Conflict);
    expect_status("mixed-lossless-member",
                  resolve_req({"codec=mixed", "stack=mps,lossless"}),
                  StatusCode::Conflict);
    expect_status("stack-duplicate",
                  resolve_req({"codec=stack", "stack=mps,shard,shard"}),
                  StatusCode::Conflict);
    expect_status("stack-lossless-first",
                  resolve_req({"codec=stack", "stack=lossless,mps"}),
                  StatusCode::Conflict);
    expect_status("stack-lossless-no-fallback",
                  resolve_req({"codec=stack", "stack=mps,lossless", "fallback=off"}),
                  StatusCode::Conflict);
    expect_status("stack-nested", resolve_req({"codec=stack", "stack=mps,mixed"}),
                  StatusCode::Conflict);
    expect_status("stack-too-deep",
                  resolve_req({"codec=stack",
                               "stack=mps,kvec,kvql,astr,shard,lattice,dictionary,pq,tt"}),
                  StatusCode::OverBudget);

    // Unsafe.
    expect_status("mps-pinned-off", resolve_req({"codec=mps", "pinned=off"}),
                  StatusCode::UnsafeConfig);
    expect_status("mps-zero-budget-no-fallback",
                  resolve_req({"codec=mps", "error_budget=0", "fallback=off"}),
                  StatusCode::UnsafeConfig);
    expect_status("mps-zero-budget-fallback",
                  resolve_req({"codec=mps", "error_budget=0", "fallback=on"}),
                  StatusCode::Ok);
    expect_status("none-pinned-off", resolve_req({"codec=none", "pinned=off"}),
                  StatusCode::Ok);
    expect_status("stack-pinned-off",
                  resolve_req({"codec=stack", "stack=mps,lossless", "pinned=off"}),
                  StatusCode::UnsafeConfig);
    expect_status("mixed-zero-budget-no-fallback",
                  resolve_req({"codec=mixed", "stack=mps,kvec", "error_budget=0",
                               "fallback=off"}),
                  StatusCode::UnsafeConfig);
    expect_status("rot-pinned-off",
                  resolve_req({"codec=rotentropy", "pinned=off"}),
                  StatusCode::UnsafeConfig);
    expect_status("rot-zero-budget-no-fallback",
                  resolve_req({"codec=rotentropy", "error_budget=0", "fallback=off"}),
                  StatusCode::UnsafeConfig);
    expect_status("rot-zero-budget-fallback",
                  resolve_req({"codec=rotentropy", "error_budget=0", "fallback=on"}),
                  StatusCode::Ok);
    expect_status("rot-budget-high",
                  resolve_req({"codec=rotentropy", "error_budget=0.3"}),
                  StatusCode::OverBudget);
    expect_status("mixedprec-pinned-off",
                  resolve_req({"codec=mixedprec", "pinned=off"}),
                  StatusCode::UnsafeConfig);
    expect_status("mixedprec-zero-budget-no-fallback",
                  resolve_req({"codec=mixedprec", "error_budget=0", "fallback=off"}),
                  StatusCode::UnsafeConfig);
    expect_status("mixedprec-zero-budget-fallback",
                  resolve_req({"codec=mixedprec", "error_budget=0", "fallback=on"}),
                  StatusCode::Ok);
    expect_status("mixedprec-budget-high",
                  resolve_req({"codec=mixedprec", "error_budget=0.3"}),
                  StatusCode::OverBudget);
}

void test_descriptor_mapping() {
    KvOptionsResult kvec = resolve_req({"codec=kvec", "bits=6", "block=64",
                                        "error_budget=0.03", "fallback=on",
                                        "min_tokens=2", "min_dim=16",
                                        "min_compression_ratio=1.1"});
    expect_status("desc-kvec", kvec, StatusCode::Ok);
    LegacyKvPolicyDescriptor kd = to_legacy_policy_descriptor(kvec.config);
    CHECK(kd.supported && kd.codec == "kvec-error-compensated");
    CHECK(kd.kvec_block_size == 64u && kd.kvec_bits == 6u);
    CHECK(kd.max_relative_error == 0.03 && kd.fallback_to_ckv2);
    CHECK(kd.min_tokens == 2u && kd.min_dim == 16u);
    CHECK(kd.min_compression_ratio == 1.1);

    KvOptionsResult kvql = resolve_req({"codec=kvql", "bits=4", "block=128"});
    expect_status("desc-kvql", kvql, StatusCode::Ok);
    LegacyKvPolicyDescriptor qd = to_legacy_policy_descriptor(kvql.config);
    CHECK(qd.supported && qd.codec == "kvql-quant-ladder");
    CHECK(qd.kvquant_block_size == 128u && qd.kvquant_bits == 4u);
    CHECK(qd.kvquant_rotate);

    KvOptionsResult astr = resolve_req({"codec=astr", "rank=24", "bits=6", "block=16",
                                        "salience=0.25,0.75"});
    expect_status("desc-astr", astr, StatusCode::Ok);
    LegacyKvPolicyDescriptor ad = to_legacy_policy_descriptor(astr.config);
    CHECK(ad.supported && ad.codec == "astr-spectral-tensor");
    CHECK(ad.astr_max_rank == 24u);
    CHECK(ad.astr_block_sizes.size() == 1u && ad.astr_block_sizes[0] == 16u);
    CHECK(ad.astr_bit_ladder == std::vector<uint8_t>({0u, 2u, 4u, 6u}));
    CHECK(ad.salience.size() == 2u && ad.salience[0] == 0.25f);
    CHECK(ad.astr_lossless_fallback && ad.fallback_to_ckv2);

    KvOptionsResult astr_auto = resolve_req({"codec=astr"});
    expect_status("desc-astr-auto", astr_auto, StatusCode::Ok);
    LegacyKvPolicyDescriptor aad = to_legacy_policy_descriptor(astr_auto.config);
    CHECK(aad.astr_block_sizes.size() == 4u);
    CHECK(aad.astr_bit_ladder == std::vector<uint8_t>({0u, 2u, 4u, 6u, 8u}));

    KvOptionsResult mps_ra = resolve_req({"codec=mps", "rank=12", "rank_adaptive=on"});
    expect_status("desc-mps-ra", mps_ra, StatusCode::Ok);
    LegacyKvPolicyDescriptor md = to_legacy_policy_descriptor(mps_ra.config);
    CHECK(md.rank_adaptive && md.rank_policy_max_rank == 12u);
    CHECK(md.rank_policy_min_rank == 1u);
    CHECK(md.rank_policy_max_rel_error == 0.05);

    LegacyKvPolicyDescriptor ckd = to_legacy_policy_descriptor(default_kv_config());
    CHECK(ckd.supported && ckd.codec == "ckv2-lossless");
    CHECK(ckd.max_relative_error == 0.05);
    CHECK(!ckd.fallback_to_ckv2);

    // R284 KVRE / KVMP policy arms map onto the legacy KvCodecPolicyConfig
    // kvrot/kvmp members with explicit bounds and fallback.
    KvOptionsResult rot = resolve_req({"codec=kv-rot-entropy", "bits=6", "block=64",
                                       "error_budget=0.03", "fallback=on",
                                       "min_tokens=2", "min_dim=16",
                                       "min_compression_ratio=1.1"});
    expect_status("desc-rot", rot, StatusCode::Ok);
    LegacyKvPolicyDescriptor rd = to_legacy_policy_descriptor(rot.config);
    CHECK(rd.supported && rd.codec == "kv-rot-entropy");
    CHECK(rd.max_relative_error == 0.03 && rd.fallback_to_ckv2);
    CHECK(rd.min_tokens == 2u && rd.min_dim == 16u);
    CHECK(rd.min_compression_ratio == 1.1);
    CHECK(rd.kvrot.block_size == 64u && rd.kvrot.bits == 6u);
    CHECK(rd.kvrot.min_bits == 2u && rd.kvrot.max_bits == 8u);
    CHECK(rd.kvrot.quant_mode == cyber_llama::kvrotent::KvRotQuantMode::Symmetric);
    CHECK(rd.kvrot.bit_mode == cyber_llama::kvrotent::KvRotBitMode::Fixed);
    CHECK(rd.kvrot.rotate && rd.kvrot.allow_entropy &&
          rd.kvrot.allow_outlier_split && rd.kvrot.allow_raw_fallback);
    CHECK(!rd.kvrot.lossless_raw);
    CHECK(rd.kvrot.target_rel_error == 0.03);
    CHECK(rd.kvrot.scale_format == cyber_llama::kvrotent::KvRotScaleFormat::Auto);

    KvOptionsResult rot_auto = resolve_req({"codec=rotentropy"});
    expect_status("desc-rot-auto", rot_auto, StatusCode::Ok);
    LegacyKvPolicyDescriptor rad = to_legacy_policy_descriptor(rot_auto.config);
    CHECK(rad.supported && rad.codec == "kv-rot-entropy");
    CHECK(rad.kvrot.block_size == 32u && rad.kvrot.bits == 8u);
    CHECK(!rad.kvrot.allow_raw_fallback && !rad.fallback_to_ckv2);

    KvOptionsResult mp = resolve_req({"codec=kv-mixed-precision", "block=128",
                                      "error_budget=0.04", "fallback=on",
                                      "min_tokens=3", "min_dim=32",
                                      "min_compression_ratio=1.2"});
    expect_status("desc-mixedprec", mp, StatusCode::Ok);
    LegacyKvPolicyDescriptor md2 = to_legacy_policy_descriptor(mp.config);
    CHECK(md2.supported && md2.codec == "kv-mixed-precision");
    CHECK(md2.max_relative_error == 0.04 && md2.fallback_to_ckv2);
    CHECK(md2.min_tokens == 3u && md2.min_dim == 32u);
    CHECK(md2.min_compression_ratio == 1.2);
    CHECK(md2.kvmp.tile_size == 128u && md2.kvmp.row_width == 0u);
    CHECK(md2.kvmp.rotate && md2.kvmp.allow_entropy &&
          md2.kvmp.allow_raw_tiles && md2.kvmp.allow_raw_fallback);
    CHECK(md2.kvmp.max_rel_error == 0.04);
    CHECK(md2.kvmp.max_tile_rel_error == 0.0 && md2.kvmp.max_abs_error == 0.0);

    KvOptionsResult mp_auto = resolve_req({"codec=mixedprec"});
    expect_status("desc-mixedprec-auto", mp_auto, StatusCode::Ok);
    LegacyKvPolicyDescriptor mad = to_legacy_policy_descriptor(mp_auto.config);
    CHECK(mad.supported && mad.codec == "kv-mixed-precision");
    CHECK(mad.kvmp.tile_size == 64u && mad.kvmp.max_rel_error == 0.05);
    CHECK(!mad.kvmp.allow_raw_fallback && !mad.fallback_to_ckv2);

    // Non-legacy and composite codecs are honestly unsupported by the legacy
    // KvCodecPolicyConfig seam.
    for (const char * name : {"none", "lossless", "lattice", "dictionary", "pq",
                              "tt", "autoencoder", "mixed", "stack"}) {
        std::string codec_expr = std::string("codec=") + name;
        std::vector<std::string> req = {codec_expr};
        if (std::string(name) == "mixed") req.push_back("stack=mps,kvec");
        if (std::string(name) == "stack") req.push_back("stack=mps,kvec");
        KvOptionsResult r = parse_and_resolve("", EnvVec{}, req);
        expect_status((std::string("desc-unsupported-") + name).c_str(), r, StatusCode::Ok);
        LegacyKvPolicyDescriptor ud = to_legacy_policy_descriptor(r.config);
        CHECK_MSG(!ud.supported, std::string("legacy descriptor should be unsupported for ") + name);
        CHECK(ud.codec.empty());
    }
}

void test_determinism_digest_tamper() {
    const std::string profile = "codec=astr\nrank=12\nbits=6\nsalience=0.5,1.5\n";
    const EnvVec env = {{"CYBER_LLAMA_SERVER_KV_ERROR_BUDGET", "0.04"}};
    const std::vector<std::string> req = {"block=16", "fallback=on"};
    KvOptionsResult a = parse_and_resolve(profile, env, req);
    KvOptionsResult b = parse_and_resolve(profile, env, req);
    expect_status("det-a", a, StatusCode::Ok);
    expect_status("det-b", b, StatusCode::Ok);
    CHECK(a.canonical == b.canonical);
    CHECK(a.sha256 == b.sha256);
    CHECK(a.applied_sources == b.applied_sources);
    CHECK(a.canonical.find("codec=astr\n") != std::string::npos);
    CHECK(a.canonical.find("salience=0.5,1.5\n") != std::string::npos);
    CHECK(a.canonical.find("rank=12\n") != std::string::npos);
    CHECK(a.canonical.find("error_budget=0.040000000000000001\n") != std::string::npos);
    CHECK(a.sha256 == sha256_hex(a.canonical));

    // Salience change changes the digest.
    KvOptionsResult c = parse_and_resolve("codec=astr\nrank=12\nbits=6\nsalience=0.5,2.5\n",
                                          env, req);
    expect_status("det-c", c, StatusCode::Ok);
    CHECK(c.sha256 != a.sha256);

    std::string reason;
    CHECK(verify_kv_options_receipt(a, &reason) && reason == "OK");

    KvOptionsResult tamper_canon = a;
    tamper_canon.canonical[0] = tamper_canon.canonical[0] == 's' ? 'x' : 's';
    reason.clear();
    CHECK(!verify_kv_options_receipt(tamper_canon, &reason));
    CHECK(reason == "RED:tamper");

    KvOptionsResult tamper_sha = a;
    tamper_sha.sha256[0] = tamper_sha.sha256[0] == '0' ? '1' : '0';
    reason.clear();
    CHECK(!verify_kv_options_receipt(tamper_sha, &reason));
    CHECK(reason == "RED:tamper");

    KvOptionsResult tamper_cfg = a;
    tamper_cfg.config.rank += 1u;
    reason.clear();
    CHECK(!verify_kv_options_receipt(tamper_cfg, &reason));
    CHECK(reason == "RED:tamper");

    KvOptionsResult tamper_reason = a;
    tamper_reason.reason = "OK:forged";
    reason.clear();
    CHECK(!verify_kv_options_receipt(tamper_reason, &reason));
    CHECK(reason == "RED:tamper");

    KvOptionsResult rejected = resolve_req({"codec=bogus"});
    reason.clear();
    CHECK(!verify_kv_options_receipt(rejected, &reason));
    CHECK(reason == "NODATA:unsupported-codec");

    // New R284 codecs: deterministic canonical text/SHA and tamper rejection.
    const std::string rot_profile = "codec=rotentropy\nbits=6\nblock=64\n";
    const EnvVec rot_env = {{"CYBER_LLAMA_SERVER_KV_ERROR_BUDGET", "0.04"}};
    KvOptionsResult rot1 = parse_and_resolve(rot_profile, rot_env, {"fallback=on"});
    KvOptionsResult rot2 = parse_and_resolve(rot_profile, rot_env, {"fallback=on"});
    expect_status("det-rot1", rot1, StatusCode::Ok);
    expect_status("det-rot2", rot2, StatusCode::Ok);
    CHECK(rot1.canonical == rot2.canonical && rot1.sha256 == rot2.sha256);
    CHECK(rot1.sha256 == sha256_hex(rot1.canonical));
    CHECK(rot1.canonical.find("codec=rotentropy\n") != std::string::npos);
    CHECK(rot1.canonical.find("bits=6\n") != std::string::npos);
    CHECK(rot1.canonical.find("block=64\n") != std::string::npos);
    CHECK(rot1.canonical.find("fallback=true\n") != std::string::npos);
    CHECK(verify_kv_options_receipt(rot1, &reason) && reason == "OK");
    KvOptionsResult rot_alias = parse_and_resolve(
        "codec=kv-rot-entropy\nbits=6\nblock=64\n", rot_env, {"fallback=on"});
    expect_status("det-rot-alias", rot_alias, StatusCode::Ok);
    CHECK(rot_alias.sha256 == rot1.sha256);

    KvOptionsResult tamper_rot = rot1;
    tamper_rot.config.block = 32u;
    reason.clear();
    CHECK(!verify_kv_options_receipt(tamper_rot, &reason));
    CHECK(reason == "RED:tamper");
    tamper_rot = rot1;
    tamper_rot.canonical.replace(tamper_rot.canonical.find("bits=6"), 6, "bits=4");
    reason.clear();
    CHECK(!verify_kv_options_receipt(tamper_rot, &reason));
    CHECK(reason == "RED:tamper");
    tamper_rot = rot1;
    tamper_rot.sha256[3] = tamper_rot.sha256[3] == 'a' ? 'b' : 'a';
    reason.clear();
    CHECK(!verify_kv_options_receipt(tamper_rot, &reason));
    CHECK(reason == "RED:tamper");

    const std::string mp_profile = "codec=mixedprec\nblock=128\n";
    KvOptionsResult mp1 = parse_and_resolve(mp_profile, rot_env, {});
    KvOptionsResult mp2 = parse_and_resolve(mp_profile, rot_env, {});
    expect_status("det-mp1", mp1, StatusCode::Ok);
    expect_status("det-mp2", mp2, StatusCode::Ok);
    CHECK(mp1.canonical == mp2.canonical && mp1.sha256 == mp2.sha256);
    CHECK(mp1.sha256 == sha256_hex(mp1.canonical));
    CHECK(mp1.canonical.find("codec=mixedprec\n") != std::string::npos);
    CHECK(mp1.canonical.find("block=128\n") != std::string::npos);
    CHECK(mp1.canonical.find("bits=0\n") != std::string::npos);
    CHECK(mp1.canonical.find("rank=0\n") != std::string::npos);
    CHECK(verify_kv_options_receipt(mp1, &reason) && reason == "OK");
    KvOptionsResult mp_alias = parse_and_resolve(
        "codec=kv-mixed-precision\nblock=128\n", rot_env, {});
    expect_status("det-mp-alias", mp_alias, StatusCode::Ok);
    CHECK(mp_alias.sha256 == mp1.sha256);
    KvOptionsResult tamper_mp = mp1;
    tamper_mp.config.codec = Codec::Rotentropy;
    reason.clear();
    CHECK(!verify_kv_options_receipt(tamper_mp, &reason));
    CHECK(reason == "RED:tamper");
    CHECK(rot1.sha256 != mp1.sha256);
    CHECK(rot1.sha256 != config_sha256(default_kv_config()));
    CHECK(mp1.sha256 != config_sha256(no_compression_kv_config()));
}

void test_kvmp_v2_defaults_digests() {
    // R372: matched-control/default digests remain byte-identical and no
    // mixedprec v2 canonical lines are emitted while options are unset/default.
    MatchedKvControls controls = make_matched_kv_controls();
    CHECK(config_sha256(controls.default_arm) ==
          "2b52f1d7881c5a0436b7d7f158076859110371b48884facde2597bf7408178ce");
    CHECK(config_sha256(controls.no_compression_arm) ==
          "d4e9fc32bc050cd30452f2a50baade87f187b228380ff44493cced155f108c4c");
    CHECK(canonical_config_text(controls.default_arm).find("mixedprec_") ==
          std::string::npos);
    CHECK(canonical_config_text(controls.no_compression_arm).find("mixedprec_") ==
          std::string::npos);
    CHECK(controls.default_arm.mixedprec_wire_version == 1u);
    CHECK(!controls.default_arm.mixedprec_compact_metadata);
    CHECK(!controls.default_arm.mixedprec_allow_w10);
    CHECK(!controls.default_arm.mixedprec_allow_w12);
    CHECK(!controls.default_arm.mixedprec_allow_w16);
    CHECK(controls.default_arm.mixedprec_allocator == 0u);

    KvOptionsResult mp_def = resolve_req({"codec=mixedprec"});
    expect_status("kvmp-v2-mp-default", mp_def, StatusCode::Ok);
    CHECK(mp_def.sha256 ==
          "d48ccea38700a1bd88928dca550245d56091c9aeb23a09a8ae3280f263e8bfd0");
    CHECK(mp_def.canonical.find("mixedprec_") == std::string::npos);
    CHECK(mp_def.config.mixedprec_wire_version == 1u);
    CHECK(!mp_def.config.mixedprec_compact_metadata);
    CHECK(!mp_def.config.mixedprec_allow_w10);
    CHECK(!mp_def.config.mixedprec_allow_w12);
    CHECK(!mp_def.config.mixedprec_allow_w16);
    CHECK(mp_def.config.mixedprec_allocator == 0u);

    // Explicit default values (including aliases/names) stay content-identical.
    KvOptionsResult mp_explicit_default = resolve_req(
        {"codec=kvmp", "mixedprec_wire_version=1",
         "kvmp_compact_metadata=off", "mixedprec_allow_w10=false",
         "kvmp_allow_w12=0", "mixedprec-allow-w16=no",
         "kvmp_allocator=legacy"});
    expect_status("kvmp-v2-explicit-default", mp_explicit_default, StatusCode::Ok);
    CHECK(mp_explicit_default.canonical == mp_def.canonical);
    CHECK(mp_explicit_default.sha256 == mp_def.sha256);
    CHECK(mp_explicit_default.config.mixedprec_allocator == 0u);
    std::string reason;
    CHECK(verify_kv_options_receipt(mp_explicit_default, &reason) && reason == "OK");

    // Non-default options reflect in canonical text and digest.
    KvOptionsResult mp_wv2 = resolve_req(
        {"codec=mixedprec", "mixedprec_wire_version=2"});
    expect_status("kvmp-v2-wire2", mp_wv2, StatusCode::Ok);
    CHECK(mp_wv2.sha256 ==
          "3f8260824ac6f66ff15aeaf180257f28459c575004db9af3a78b6f70c348f5ad");
    CHECK(mp_wv2.canonical.find("mixedprec_wire_version=2\n") != std::string::npos);
    CHECK(mp_wv2.canonical.find("mixedprec_compact_metadata=") == std::string::npos);
    CHECK(mp_wv2.config.mixedprec_wire_version == 2u);
    CHECK(mp_wv2.sha256 != mp_def.sha256);

    KvOptionsResult mp_full = resolve_req(
        {"codec=mixedprec", "mixedprec_wire_version=2",
         "mixedprec_compact_metadata=on", "mixedprec_allow_w10=on",
         "mixedprec_allow_w12=on", "mixedprec_allow_w16=on",
         "mixedprec_allocator=refine"});
    expect_status("kvmp-v2-full", mp_full, StatusCode::Ok);
    CHECK(mp_full.sha256 ==
          "e687fd0fbdd7e16a3128e98283292abcc80e99f7f75315c1d82532c85f60011c");
    CHECK(mp_full.config.mixedprec_wire_version == 2u);
    CHECK(mp_full.config.mixedprec_compact_metadata);
    CHECK(mp_full.config.mixedprec_allow_w10);
    CHECK(mp_full.config.mixedprec_allow_w12);
    CHECK(mp_full.config.mixedprec_allow_w16);
    CHECK(mp_full.config.mixedprec_allocator == 1u);
    CHECK(mp_full.canonical.find("mixedprec_wire_version=2\n") != std::string::npos);
    CHECK(mp_full.canonical.find("mixedprec_compact_metadata=true\n") !=
          std::string::npos);
    CHECK(mp_full.canonical.find("mixedprec_allow_w10=true\n") != std::string::npos);
    CHECK(mp_full.canonical.find("mixedprec_allow_w12=true\n") != std::string::npos);
    CHECK(mp_full.canonical.find("mixedprec_allow_w16=true\n") != std::string::npos);
    CHECK(mp_full.canonical.find("mixedprec_allocator=1\n") != std::string::npos);
    CHECK(mp_full.sha256 == sha256_hex(mp_full.canonical));
    CHECK(verify_kv_options_receipt(mp_full, &reason) && reason == "OK");
    CHECK(mp_full.sha256 != mp_wv2.sha256);
    CHECK(mp_full.sha256 != config_sha256(controls.default_arm));
    CHECK(mp_full.sha256 != config_sha256(controls.no_compression_arm));

    // Every individual option changes the receipt digest.
    KvOptionsResult no_alloc = resolve_req(
        {"codec=mixedprec", "mixedprec_wire_version=2",
         "mixedprec_compact_metadata=on", "mixedprec_allow_w10=on",
         "mixedprec_allow_w12=on", "mixedprec_allow_w16=on"});
    expect_status("kvmp-v2-no-alloc", no_alloc, StatusCode::Ok);
    CHECK(no_alloc.sha256 != mp_full.sha256);
    KvOptionsResult no_compact = resolve_req(
        {"codec=mixedprec", "mixedprec_wire_version=2",
         "mixedprec_allow_w10=on", "mixedprec_allow_w12=on",
         "mixedprec_allow_w16=on", "mixedprec_allocator=1"});
    expect_status("kvmp-v2-no-compact", no_compact, StatusCode::Ok);
    CHECK(no_compact.sha256 != mp_full.sha256);
    KvOptionsResult no_w10 = resolve_req(
        {"codec=mixedprec", "mixedprec_wire_version=2",
         "mixedprec_compact_metadata=on", "mixedprec_allow_w12=on",
         "mixedprec_allow_w16=on", "mixedprec_allocator=1"});
    expect_status("kvmp-v2-no-w10", no_w10, StatusCode::Ok);
    CHECK(no_w10.sha256 != mp_full.sha256);
    KvOptionsResult no_w12 = resolve_req(
        {"codec=mixedprec", "mixedprec_wire_version=2",
         "mixedprec_compact_metadata=on", "mixedprec_allow_w10=on",
         "mixedprec_allow_w16=on", "mixedprec_allocator=1"});
    expect_status("kvmp-v2-no-w12", no_w12, StatusCode::Ok);
    CHECK(no_w12.sha256 != mp_full.sha256);
    KvOptionsResult no_w16 = resolve_req(
        {"codec=mixedprec", "mixedprec_wire_version=2",
         "mixedprec_compact_metadata=on", "mixedprec_allow_w10=on",
         "mixedprec_allow_w12=on", "mixedprec_allocator=1"});
    expect_status("kvmp-v2-no-w16", no_w16, StatusCode::Ok);
    CHECK(no_w16.sha256 != mp_full.sha256);

    // v1 wire with allocator refinement is valid (allocator is not wire-v2
    // only) and still changes the digest without adding v2 wire flags.
    KvOptionsResult alloc_v1 = resolve_req(
        {"codec=mixedprec", "mixedprec_allocator=1"});
    expect_status("kvmp-v2-alloc-v1", alloc_v1, StatusCode::Ok);
    CHECK(alloc_v1.sha256 ==
          "d06993bffe36f1c3a77d4254af1a432e0137a55cd490613085c1cf8abf6b9bf5");
    CHECK(alloc_v1.config.mixedprec_wire_version == 1u);
    CHECK(alloc_v1.config.mixedprec_allocator == 1u);
    CHECK(alloc_v1.canonical.find("mixedprec_wire_version=") == std::string::npos);
    CHECK(alloc_v1.canonical.find("mixedprec_allocator=1\n") != std::string::npos);
    CHECK(alloc_v1.sha256 != mp_def.sha256);
}

void test_kvmp_v2_parsing_precedence_aliases() {
    // Typed parser: canonical, alias and hyphenated forms.
    ParseResult p = parse_typed_options(
        {"--codec=kvmp", "--mixedprec-wire-version=2",
         "mixedprec_compact_metadata=true", "kvmp_allow_w10=on",
         "mixedprec-allow-w12=1", "--KVMP_ALLOW_W16=yes",
         "kvmp_allocator=refine"});
    CHECK(p.ok());
    CHECK(p.options.has_any());
    CHECK(p.options.codec.has_value() && *p.options.codec == "kvmp");
    CHECK(p.options.mixedprec_wire_version.has_value() &&
          *p.options.mixedprec_wire_version == 2u);
    CHECK(p.options.mixedprec_compact_metadata.has_value() &&
          *p.options.mixedprec_compact_metadata);
    CHECK(p.options.mixedprec_allow_w10.has_value() &&
          *p.options.mixedprec_allow_w10);
    CHECK(p.options.mixedprec_allow_w12.has_value() &&
          *p.options.mixedprec_allow_w12);
    CHECK(p.options.mixedprec_allow_w16.has_value() &&
          *p.options.mixedprec_allow_w16);
    CHECK(p.options.mixedprec_allocator.has_value() &&
          *p.options.mixedprec_allocator == 1u);
    KvOptionsResult typed =
        resolve_kv_options(nullptr, nullptr, &p.options);
    expect_status("kvmp-v2-typed-parsed", typed, StatusCode::Ok);
    CHECK(typed.sha256 ==
          "e687fd0fbdd7e16a3128e98283292abcc80e99f7f75315c1d82532c85f60011c");

    // Structured key=value / colon and flat JSON profiles.
    KvOptionsResult prof = parse_and_resolve(
        "codec: mixedprec\n"
        "mixedprec_wire_version = 2\n"
        "kvmp_compact_metadata: on\n"
        "mixedprec-allow-w10=on\n"
        "kvmp_allow_w12: true\n"
        "mixedprec_allow_w16=yes\n"
        "kvmp_allocator=downgrade-refine\n",
        EnvVec{}, {});
    expect_status("kvmp-v2-profile", prof, StatusCode::Ok);
    CHECK(prof.sha256 == typed.sha256);
    CHECK(prof.applied_sources.size() == 1u && prof.applied_sources[0] == "profile");

    KvOptionsResult json = parse_and_resolve(
        "{\"codec\":\"kv-mixed-precision\",\"mixedprec_wire_version\":2,"
        "\"mixedprec_compact_metadata\":true,\"kvmp_allow_w10\":true,"
        "\"mixedprec_allow_w12\":1,\"kvmp_allow_w16\":\"yes\","
        "\"mixedprec_allocator\":\"greedy-refine\"}",
        EnvVec{}, {});
    expect_status("kvmp-v2-json", json, StatusCode::Ok);
    CHECK(json.sha256 == typed.sha256);
    CHECK(json.applied_sources.size() == 1u && json.applied_sources[0] == "profile");

    // Env parsing: canonical names and kvmp aliases.
    const EnvVec env = {
        {"CYBER_LLAMA_SERVER_KV_CODEC", "mixedprec"},
        {"CYBER_LLAMA_SERVER_KV_MIXEDPREC_WIRE_VERSION", "2"},
        {"CYBER_LLAMA_SERVER_KV_KVMP_COMPACT_METADATA", "on"},
        {"CYBER_LLAMA_SERVER_KV_MIXEDPREC_ALLOW_W10", "1"},
        {"CYBER_LLAMA_SERVER_KV_KVMP_ALLOW_W12", "true"},
        {"CYBER_LLAMA_SERVER_KV_MIXEDPREC_ALLOW_W16", "yes"},
        {"CYBER_LLAMA_SERVER_KV_KVMP_ALLOCATOR", "refine"},
    };
    KvOptionsResult env_r = parse_and_resolve("", env, {});
    expect_status("kvmp-v2-env", env_r, StatusCode::Ok);
    CHECK(env_r.sha256 == typed.sha256);
    CHECK(env_r.applied_sources.size() == 1u && env_r.applied_sources[0] == "env");

    // Precedence default < profile < env < request, including an explicit
    // request override that disables an env-enabled flag.
    const std::string layer_profile =
        "codec=mixedprec\n"
        "mixedprec_wire_version=2\n"
        "mixedprec_compact_metadata=off\n"
        "mixedprec_allocator=greedy\n";
    const EnvVec layer_env = {
        {"CYBER_LLAMA_SERVER_KV_MIXEDPREC_COMPACT_METADATA", "on"},
        {"CYBER_LLAMA_SERVER_KV_MIXEDPREC_ALLOCATOR", "refine"},
        {"CYBER_LLAMA_SERVER_KV_MIXEDPREC_ALLOW_W10", "on"},
    };
    const std::vector<std::string> layer_req = {
        "mixedprec_allow_w10=off", "mixedprec_allow_w12=on"};
    KvOptionsResult layered =
        parse_and_resolve(layer_profile, layer_env, layer_req);
    expect_status("kvmp-v2-precedence", layered, StatusCode::Ok);
    CHECK(layered.config.mixedprec_wire_version == 2u);
    CHECK(layered.config.mixedprec_compact_metadata);
    CHECK(layered.config.mixedprec_allocator == 1u);
    CHECK(!layered.config.mixedprec_allow_w10);
    CHECK(layered.config.mixedprec_allow_w12);
    CHECK(!layered.config.mixedprec_allow_w16);
    CHECK(layered.applied_sources.size() == 3u);
    CHECK(layered.applied_sources[0] == "profile");
    CHECK(layered.applied_sources[1] == "env");
    CHECK(layered.applied_sources[2] == "request");
    KvOptionsResult layered_alt = resolve_req(
        {"codec=mixedprec", "mixedprec_wire_version=2",
         "mixedprec_compact_metadata=on", "mixedprec_allocator=1",
         "mixedprec_allow_w10=off", "mixedprec_allow_w12=1"});
    expect_status("kvmp-v2-precedence-alt", layered_alt, StatusCode::Ok);
    CHECK(layered_alt.canonical == layered.canonical);
    CHECK(layered_alt.sha256 == layered.sha256);

    // Raw API path and lower-layer conflict overridden by a higher layer.
    RawKvOptions raw;
    raw.codec = "mixedprec";
    raw.mixedprec_wire_version = 2u;
    raw.mixedprec_compact_metadata = true;
    raw.mixedprec_allow_w10 = true;
    raw.mixedprec_allow_w12 = true;
    raw.mixedprec_allow_w16 = true;
    raw.mixedprec_allocator = 1u;
    KvOptionsResult raw_r = resolve_kv_options(nullptr, nullptr, &raw);
    expect_status("kvmp-v2-raw", raw_r, StatusCode::Ok);
    CHECK(raw_r.sha256 == typed.sha256);

    RawKvOptions low;
    low.codec = "mixedprec";
    low.mixedprec_compact_metadata = true; // v1 default would conflict alone
    RawKvOptions high;
    high.mixedprec_wire_version = 2u;
    KvOptionsResult fixed = resolve_kv_options(&low, nullptr, &high);
    expect_status("kvmp-v2-override-conflict", fixed, StatusCode::Ok);
    CHECK(fixed.config.mixedprec_wire_version == 2u);
    CHECK(fixed.config.mixedprec_compact_metadata);
    KvOptionsResult broken = resolve_kv_options(&low, nullptr, nullptr);
    expect_status("kvmp-v2-low-conflict", broken, StatusCode::Conflict);

    RawKvOptions valid_v2;
    valid_v2.codec = "mixedprec";
    valid_v2.mixedprec_wire_version = 2u;
    valid_v2.mixedprec_compact_metadata = true;
    RawKvOptions downgrade;
    downgrade.mixedprec_wire_version = 1u;
    KvOptionsResult broken_v2 = resolve_kv_options(&valid_v2, nullptr, &downgrade);
    expect_status("kvmp-v2-downgrade-conflict", broken_v2, StatusCode::Conflict);

    // A profile containing only new options combines with a request codec.
    KvOptionsResult split = parse_and_resolve(
        "mixedprec_wire_version=2\n", EnvVec{}, {"codec=mixedprec"});
    expect_status("kvmp-v2-split-layers", split, StatusCode::Ok);
    CHECK(split.config.mixedprec_wire_version == 2u);
    CHECK(split.applied_sources.size() == 2u);
    CHECK(split.applied_sources[0] == "profile");
    CHECK(split.applied_sources[1] == "request");
    CHECK(split.sha256 ==
          "3f8260824ac6f66ff15aeaf180257f28459c575004db9af3a78b6f70c348f5ad");

    // Named/numeric allocator values and aliases parse to 0/1.
    struct AllocCase {
        const char * value;
        uint32_t expected;
    };
    const std::vector<AllocCase> alloc_cases = {
        {"0", 0u}, {"legacy", 0u}, {"greedy", 0u}, {"legacy-greedy", 0u},
        {"1", 1u}, {"refine", 1u}, {"downgrade", 1u}, {"greedy_refine", 1u},
        {"downgrade-refine", 1u},
    };
    for (const AllocCase & tc : alloc_cases) {
        KvOptionsResult r = resolve_req(
            {"codec=mixedprec", std::string("mixedprec_allocator=") + tc.value});
        expect_status((std::string("kvmp-alloc-") + tc.value).c_str(),
                      r, StatusCode::Ok);
        CHECK_MSG(r.config.mixedprec_allocator == tc.expected, tc.value);
    }
    KvOptionsResult plus_wire = resolve_req(
        {"codec=mixedprec", "mixedprec_wire_version=+2"});
    expect_status("kvmp-v2-wire-plus2", plus_wire, StatusCode::Ok);
    CHECK(plus_wire.config.mixedprec_wire_version == 2u);
}

void test_kvmp_v2_bounds_conflicts_safety() {
    // Bounds / malformed values.
    expect_status("kvmp-wire-zero", resolve_req({"codec=mixedprec",
                  "mixedprec_wire_version=0"}), StatusCode::OutOfRange);
    expect_status("kvmp-wire-three", resolve_req({"codec=mixedprec",
                  "mixedprec_wire_version=3"}), StatusCode::OutOfRange);
    expect_status("kvmp-wire-negative", resolve_req({"codec=mixedprec",
                  "mixedprec_wire_version=-1"}), StatusCode::OutOfRange);
    expect_status("kvmp-wire-nonnumeric", resolve_req({"codec=mixedprec",
                  "mixedprec_wire_version=v2"}), StatusCode::InvalidValue);
    expect_status("kvmp-wire-huge", resolve_req({"codec=mixedprec",
                  "mixedprec_wire_version=4294967296"}), StatusCode::OverBudget);
    expect_status("kvmp-wire-empty", resolve_req({"codec=mixedprec",
                  "mixedprec_wire_version="}), StatusCode::InvalidValue);
    expect_status("kvmp-compact-invalid", resolve_req({"codec=mixedprec",
                  "mixedprec_wire_version=2",
                  "mixedprec_compact_metadata=maybe"}), StatusCode::InvalidValue);
    expect_status("kvmp-w10-invalid", resolve_req({"codec=mixedprec",
                  "mixedprec_wire_version=2",
                  "mixedprec_allow_w10=perhaps"}), StatusCode::InvalidValue);
    expect_status("kvmp-w12-invalid", resolve_req({"codec=mixedprec",
                  "mixedprec_wire_version=2",
                  "mixedprec_allow_w12=2"}), StatusCode::InvalidValue);
    expect_status("kvmp-w16-invalid", resolve_req({"codec=mixedprec",
                  "mixedprec_wire_version=2",
                  "mixedprec_allow_w16=maybe"}), StatusCode::InvalidValue);
    expect_status("kvmp-alloc-two", resolve_req({"codec=mixedprec",
                  "mixedprec_allocator=2"}), StatusCode::OutOfRange);
    expect_status("kvmp-alloc-negative", resolve_req({"codec=mixedprec",
                  "mixedprec_allocator=-1"}), StatusCode::OutOfRange);
    expect_status("kvmp-alloc-unknown-name", resolve_req({"codec=mixedprec",
                  "mixedprec_allocator=turbo"}), StatusCode::InvalidValue);
    expect_status("kvmp-alloc-empty", resolve_req({"codec=mixedprec",
                  "mixedprec_allocator="}), StatusCode::InvalidValue);
    expect_status("kvmp-dup-wire-alias", resolve_req({"codec=mixedprec",
                  "mixedprec_wire_version=2", "kvmp_wire_version=2"}),
                  StatusCode::DuplicateOption);
    expect_status("kvmp-dup-compact-alias", resolve_req({"codec=mixedprec",
                  "mixedprec_wire_version=2",
                  "mixedprec_compact_metadata=on",
                  "kvmp_compact_metadata=on"}), StatusCode::DuplicateOption);
    expect_status("kvmp-dup-alloc-alias", resolve_req({"codec=mixedprec",
                  "mixedprec_allocator=0", "kvmp_allocator=1"}),
                  StatusCode::DuplicateOption);
    expect_status("kvmp-unknown-option", resolve_req({"codec=mixedprec",
                  "mixedprec_bogus=1"}), StatusCode::UnknownOption);

    RawKvOptions raw_bad;
    raw_bad.codec = "mixedprec";
    raw_bad.mixedprec_wire_version = 3u;
    expect_status("kvmp-raw-wire-bad", resolve_kv_options(nullptr, nullptr, &raw_bad),
                  StatusCode::OutOfRange);
    raw_bad.mixedprec_wire_version = 70000u;
    expect_status("kvmp-raw-wire-huge", resolve_kv_options(nullptr, nullptr, &raw_bad),
                  StatusCode::OutOfRange);
    raw_bad.mixedprec_wire_version = 2u;
    raw_bad.mixedprec_allocator = 2u;
    expect_status("kvmp-raw-alloc-bad", resolve_kv_options(nullptr, nullptr, &raw_bad),
                  StatusCode::OutOfRange);

    KvOptionsResult base = resolve_req({"codec=mixedprec"});
    expect_status("kvmp-validate-base", base, StatusCode::Ok);
    ResolvedKvConfig mc = base.config;
    mc.mixedprec_wire_version = 3u;
    CHECK(validate_resolved_kv_config(mc) == StatusCode::OutOfRange);
    mc = base.config;
    mc.mixedprec_allocator = 2u;
    CHECK(validate_resolved_kv_config(mc) == StatusCode::OutOfRange);
    mc = base.config;
    mc.mixedprec_wire_version = 2u;
    CHECK(validate_resolved_kv_config(mc) == StatusCode::Ok);
    mc.mixedprec_compact_metadata = true;
    CHECK(validate_resolved_kv_config(mc) == StatusCode::Ok);
    mc = base.config;
    mc.mixedprec_compact_metadata = true;
    CHECK(validate_resolved_kv_config(mc) == StatusCode::Conflict);

    // v1 with v2-only flags is a typed conflict.
    expect_status("kvmp-v1-compact-conflict",
                  resolve_req({"codec=mixedprec",
                               "mixedprec_compact_metadata=on"}),
                  StatusCode::Conflict);
    expect_status("kvmp-v1-w10-conflict",
                  resolve_req({"codec=mixedprec", "mixedprec_allow_w10=on"}),
                  StatusCode::Conflict);
    expect_status("kvmp-v1-w12-conflict",
                  resolve_req({"codec=mixedprec", "mixedprec_allow_w12=on"}),
                  StatusCode::Conflict);
    expect_status("kvmp-v1-w16-conflict",
                  resolve_req({"codec=mixedprec", "mixedprec_allow_w16=on"}),
                  StatusCode::Conflict);
    expect_status("kvmp-explicit-v1-compact-conflict",
                  resolve_req({"codec=mixedprec", "mixedprec_wire_version=1",
                               "mixedprec_compact_metadata=on"}),
                  StatusCode::Conflict);
    KvOptionsResult v2_plain = resolve_req(
        {"codec=mixedprec", "mixedprec_wire_version=2",
         "mixedprec_compact_metadata=off", "mixedprec_allow_w10=off",
         "mixedprec_allow_w12=off", "mixedprec_allow_w16=off",
         "mixedprec_allocator=0"});
    expect_status("kvmp-v2-explicit-off-ok", v2_plain, StatusCode::Ok);
    CHECK(v2_plain.config.mixedprec_wire_version == 2u);
    KvOptionsResult v2_alloc_no_compact = resolve_req(
        {"codec=mixedprec", "mixedprec_wire_version=2",
         "mixedprec_allocator=refine"});
    expect_status("kvmp-v2-alloc-no-compact-ok", v2_alloc_no_compact,
                  StatusCode::Ok);
    CHECK(v2_alloc_no_compact.config.mixedprec_allocator == 1u);

    // Non-mixedprec codecs reject non-default KVMP fields.
    expect_status("kvmp-ckv2-wire-conflict",
                  resolve_req({"codec=ckv2", "mixedprec_wire_version=2"}),
                  StatusCode::Conflict);
    expect_status("kvmp-kvec-compact-conflict",
                  resolve_req({"codec=kvec", "mixedprec_wire_version=2",
                               "mixedprec_compact_metadata=on"}),
                  StatusCode::Conflict);
    expect_status("kvmp-rot-alloc-conflict",
                  resolve_req({"codec=rotentropy", "mixedprec_allocator=1"}),
                  StatusCode::Conflict);
    expect_status("kvmp-ckv2-w10-conflict",
                  resolve_req({"codec=ckv2", "mixedprec_wire_version=2",
                               "mixedprec_allow_w10=on"}),
                  StatusCode::Conflict);
    expect_status("kvmp-mixed-wire-conflict",
                  resolve_req({"codec=mixed", "stack=mps,kvec",
                               "mixedprec_wire_version=2"}),
                  StatusCode::Conflict);
    expect_status("kvmp-stack-alloc-conflict",
                  resolve_req({"codec=stack", "stack=mps,kvec",
                               "mixedprec_allocator=1"}),
                  StatusCode::Conflict);
    // Explicit defaults stay inert on non-mixedprec codecs.
    expect_status("kvmp-kvec-explicit-default-ok",
                  resolve_req({"codec=kvec", "bits=6", "block=32",
                               "mixedprec_wire_version=1",
                               "mixedprec_compact_metadata=off",
                               "mixedprec_allow_w10=false",
                               "mixedprec_allocator=0"}),
                  StatusCode::Ok);

    // Safety gates still apply with v2 options enabled.
    expect_status("kvmp-v2-pinned-off",
                  resolve_req({"codec=mixedprec", "mixedprec_wire_version=2",
                               "mixedprec_compact_metadata=on",
                               "pinned=off"}),
                  StatusCode::UnsafeConfig);
    expect_status("kvmp-v2-zero-budget-no-fallback",
                  resolve_req({"codec=mixedprec", "mixedprec_wire_version=2",
                               "mixedprec_compact_metadata=on",
                               "error_budget=0", "fallback=off"}),
                  StatusCode::UnsafeConfig);
    expect_status("kvmp-v2-zero-budget-fallback",
                  resolve_req({"codec=mixedprec", "mixedprec_wire_version=2",
                               "mixedprec_compact_metadata=on",
                               "error_budget=0", "fallback=on"}),
                  StatusCode::Ok);
    expect_status("kvmp-v2-budget-high",
                  resolve_req({"codec=mixedprec", "mixedprec_wire_version=2",
                               "mixedprec_compact_metadata=on",
                               "error_budget=0.3"}),
                  StatusCode::OverBudget);
}

void test_kvmp_v2_secret_tamper_descriptor() {
    // Secrets / env injection / control chars / oversized values.
    expect_status("kvmp-secret-key",
                  resolve_req({"codec=mixedprec", "mixedprec_wire_version=2",
                               "api_key=sk-live-abc"}),
                  StatusCode::SecretDetected);
    expect_status("kvmp-secret-value",
                  resolve_req({"codec=mixedprec",
                               "mixedprec_allocator=sk-live-abc"}),
                  StatusCode::SecretDetected);
    KvOptionsResult prof_secret = parse_and_resolve(
        "codec=mixedprec\nmixedprec_wire_version=2\npassword=hunter2\n",
        EnvVec{}, {});
    expect_status("kvmp-profile-secret", prof_secret, StatusCode::SecretDetected);
    KvOptionsResult json_secret = parse_and_resolve(
        "{\"codec\":\"mixedprec\",\"mixedprec_wire_version\":2,"
        "\"password\":\"hunter2\"}",
        EnvVec{}, {});
    expect_status("kvmp-json-secret", json_secret, StatusCode::SecretDetected);
    EnvVec env_secret_name = {
        {"CYBER_LLAMA_SERVER_KV_MIXEDPREC_SECRET", "hunter2"}};
    expect_status("kvmp-env-secret-name",
                  parse_and_resolve("", env_secret_name, {}),
                  StatusCode::SecretDetected);
    EnvVec env_secret_value = {
        {"CYBER_LLAMA_SERVER_KV_MIXEDPREC_ALLOCATOR", "sk-live-abc"}};
    expect_status("kvmp-env-secret-value",
                  parse_and_resolve("", env_secret_value, {}),
                  StatusCode::SecretDetected);
    EnvVec env_inject = {
        {"CYBER_LLAMA_SERVER_KV_MIXEDPREC_WIRE_VERSION", "2;rm -rf /"}};
    expect_status("kvmp-env-injection",
                  parse_and_resolve("codec=mixedprec\n", env_inject, {}),
                  StatusCode::EnvInjection);
    EnvVec env_newline = {
        {"CYBER_LLAMA_SERVER_KV_MIXEDPREC_COMPACT_METADATA", "on\nCODEC=kvql"}};
    expect_status("kvmp-env-newline",
                  parse_and_resolve("codec=mixedprec\nmixedprec_wire_version=2\n",
                                    env_newline, {}),
                  StatusCode::EnvInjection);
    EnvVec env_bad_name = {
        {"CYBER_LLAMA_SERVER_KV_MIXEDPREC-WIRE-VERSION", "2"}};
    expect_status("kvmp-env-bad-name",
                  parse_and_resolve("", env_bad_name, {}),
                  StatusCode::EnvInjection);
    KvOptionsResult ctrl = parse_and_resolve(
        std::string("codec=mixedprec\nmixedprec_allocator=refine\x01\n"),
        EnvVec{}, {});
    expect_status("kvmp-structured-control", ctrl, StatusCode::MalformedConfig);
    expect_status("kvmp-long-value",
                  resolve_req({"codec=mixedprec", "mixedprec_wire_version=2",
                               "mixedprec_allocator=" + std::string(300, 'a')}),
                  StatusCode::OverBudget);

    // Receipt determinism + tamper detection for every new field.
    KvOptionsResult a = resolve_req(
        {"codec=mixedprec", "mixedprec_wire_version=2",
         "mixedprec_compact_metadata=on", "mixedprec_allow_w10=on",
         "mixedprec_allow_w12=on", "mixedprec_allow_w16=on",
         "mixedprec_allocator=refine"});
    KvOptionsResult b = resolve_req(
        {"codec=kvmp", "kvmp_wire_version=2",
         "kvmp_compact_metadata=on", "kvmp_allow_w10=on",
         "kvmp_allow_w12=on", "kvmp_allow_w16=on",
         "kvmp_allocator=1"});
    expect_status("kvmp-tamper-a", a, StatusCode::Ok);
    expect_status("kvmp-tamper-b", b, StatusCode::Ok);
    CHECK(a.canonical == b.canonical && a.sha256 == b.sha256);
    std::string reason;
    CHECK(verify_kv_options_receipt(a, &reason) && reason == "OK");

    KvOptionsResult t = a;
    t.canonical.replace(t.canonical.find("mixedprec_wire_version=2"), 24,
                        "mixedprec_wire_version=1");
    reason.clear();
    CHECK(!verify_kv_options_receipt(t, &reason));
    CHECK(reason == "RED:tamper");
    t = a;
    t.sha256[0] = t.sha256[0] == 'e' ? 'f' : 'e';
    reason.clear();
    CHECK(!verify_kv_options_receipt(t, &reason));
    CHECK(reason == "RED:tamper");
    t = a;
    t.config.mixedprec_wire_version = 1u;
    reason.clear();
    CHECK(!verify_kv_options_receipt(t, &reason));
    CHECK(reason == "RED:tamper");
    t = a;
    t.config.mixedprec_compact_metadata = false;
    reason.clear();
    CHECK(!verify_kv_options_receipt(t, &reason));
    CHECK(reason == "RED:tamper");
    t = a;
    t.config.mixedprec_allow_w10 = false;
    reason.clear();
    CHECK(!verify_kv_options_receipt(t, &reason));
    CHECK(reason == "RED:tamper");
    t = a;
    t.config.mixedprec_allow_w12 = false;
    reason.clear();
    CHECK(!verify_kv_options_receipt(t, &reason));
    CHECK(reason == "RED:tamper");
    t = a;
    t.config.mixedprec_allow_w16 = false;
    reason.clear();
    CHECK(!verify_kv_options_receipt(t, &reason));
    CHECK(reason == "RED:tamper");
    t = a;
    t.config.mixedprec_allocator = 0u;
    reason.clear();
    CHECK(!verify_kv_options_receipt(t, &reason));
    CHECK(reason == "RED:tamper");
    t = a;
    t.reason = "OK:forged";
    reason.clear();
    CHECK(!verify_kv_options_receipt(t, &reason));
    CHECK(reason == "RED:tamper");
    KvOptionsResult rejected = resolve_req(
        {"codec=mixedprec", "mixedprec_compact_metadata=on"});
    reason.clear();
    CHECK(!verify_kv_options_receipt(rejected, &reason));
    CHECK(reason == "RED:conflict");

    // Legacy descriptor maps every kvmp v2 field (default-inert v1 first).
    KvOptionsResult mp_def = resolve_req({"codec=mixedprec"});
    expect_status("kvmp-desc-default", mp_def, StatusCode::Ok);
    LegacyKvPolicyDescriptor dd = to_legacy_policy_descriptor(mp_def.config);
    CHECK(dd.supported && dd.codec == "kv-mixed-precision");
    CHECK(dd.kvmp.wire_version == 1u);
    CHECK(!dd.kvmp.compact_metadata);
    CHECK(!dd.kvmp.allow_w10 && !dd.kvmp.allow_w12 && !dd.kvmp.allow_w16);
    CHECK(dd.kvmp.allocator == 0u);
    CHECK(dd.kvmp.tile_size == 64u && dd.kvmp.row_width == 0u);
    CHECK(dd.kvmp.max_rel_error == 0.05);
    CHECK(!dd.kvmp.allow_raw_fallback && !dd.fallback_to_ckv2);

    KvOptionsResult mp_v2 = resolve_req(
        {"codec=mixedprec", "block=128", "error_budget=0.03",
         "fallback=on", "mixedprec_wire_version=2",
         "mixedprec_compact_metadata=on", "mixedprec_allow_w10=on",
         "mixedprec_allow_w12=on", "mixedprec_allow_w16=on",
         "mixedprec_allocator=refine"});
    expect_status("kvmp-desc-v2", mp_v2, StatusCode::Ok);
    LegacyKvPolicyDescriptor vd = to_legacy_policy_descriptor(mp_v2.config);
    CHECK(vd.supported && vd.codec == "kv-mixed-precision");
    CHECK(vd.max_relative_error == 0.03 && vd.fallback_to_ckv2);
    CHECK(vd.kvmp.tile_size == 128u && vd.kvmp.row_width == 0u);
    CHECK(vd.kvmp.rotate && vd.kvmp.allow_entropy &&
          vd.kvmp.allow_raw_tiles && vd.kvmp.allow_raw_fallback);
    CHECK(vd.kvmp.max_rel_error == 0.03);
    CHECK(vd.kvmp.max_tile_rel_error == 0.0 && vd.kvmp.max_abs_error == 0.0);
    CHECK(vd.kvmp.wire_version == 2u);
    CHECK(vd.kvmp.compact_metadata);
    CHECK(vd.kvmp.allow_w10 && vd.kvmp.allow_w12 && vd.kvmp.allow_w16);
    CHECK(vd.kvmp.allocator == 1u);

    KvOptionsResult mp_w10 = resolve_req(
        {"codec=mixedprec", "mixedprec_wire_version=2",
         "mixedprec_allow_w10=on"});
    expect_status("kvmp-desc-w10", mp_w10, StatusCode::Ok);
    LegacyKvPolicyDescriptor wd = to_legacy_policy_descriptor(mp_w10.config);
    CHECK(wd.kvmp.wire_version == 2u);
    CHECK(!wd.kvmp.compact_metadata);
    CHECK(wd.kvmp.allow_w10 && !wd.kvmp.allow_w12 && !wd.kvmp.allow_w16);
    CHECK(wd.kvmp.allocator == 0u);

    KvOptionsResult mp_alloc1 = resolve_req(
        {"codec=mixedprec", "mixedprec_allocator=1"});
    expect_status("kvmp-desc-alloc-v1", mp_alloc1, StatusCode::Ok);
    LegacyKvPolicyDescriptor ad = to_legacy_policy_descriptor(mp_alloc1.config);
    CHECK(ad.kvmp.wire_version == 1u);
    CHECK(!ad.kvmp.compact_metadata);
    CHECK(!ad.kvmp.allow_w10 && !ad.kvmp.allow_w12 && !ad.kvmp.allow_w16);
    CHECK(ad.kvmp.allocator == 1u);
}

} // namespace

int main() {
    test_sha256_and_names();
    test_default_and_controls();
    test_all_codecs_parse_and_resolve();
    test_new_codec_aliases_defaults_precedence();
    test_typed_and_structured_parsing();
    test_precedence_layers();
    test_env_injection_and_secrets();
    test_malformed_invalid_ranges();
    test_conflicts_and_unsafe();
    test_descriptor_mapping();
    test_determinism_digest_tamper();
    test_kvmp_v2_defaults_digests();
    test_kvmp_v2_parsing_precedence_aliases();
    test_kvmp_v2_bounds_conflicts_safety();
    test_kvmp_v2_secret_tamper_descriptor();

    std::printf("server_kv_options: %d passed, %d failed\n", g_tr.passed, g_tr.failed);
    return g_tr.failed == 0 ? 0 : 1;
}
