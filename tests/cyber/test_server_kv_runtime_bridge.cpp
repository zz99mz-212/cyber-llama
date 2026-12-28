// SPDX-License-Identifier: MIT
// Provenance-Declaration: cyber-llama fork addition (commit 128a487c7, module server_kv_runtime_bridge; rights MIT-llama-fork; base LICENSE MIT, NOTICE.cyber.md).
// Origin: standard-engineering.
// Clean-room: authored for cyber-llama from published algorithms, standard mathematics, public specifications and concept-level design notes; no third-party or sibling-repository code copied (NOTICE.cyber.md section 2).
// Provenance note: author declaration observed on disk; not an independent legal attestation.
// -----------------------------------------------------------------------------
// R364 tests for the clean-room deterministic server KV configuration ->
// attention-aware runtime bridge prototype.
//
// Synthetic fixtures only (labelled SYNTHETIC). Classical CPU deterministic
// code; no quantum, GPU, accelerator, wall-clock or real-model quality claim.
// -----------------------------------------------------------------------------

#include "cyber_llama/server_kv_runtime_bridge.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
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

using namespace cyber_llama::serverkvrt;
using cyber_llama::kvae::AttentionInput;
using cyber_llama::horizon::KvCodecPolicyConfig;
using cyber_llama::horizon::KvCodecPolicy;
using cyber_llama::serverkv::Codec;
namespace horizon = cyber_llama::horizon;
namespace kvrt = cyber_llama::kvrt;

void expect_ok(const std::string & label, const Status & st) {
    CHECK_MSG(st.ok() && st.token() == "OK",
              label + ": expected OK got " + st.token());
}

void expect_kind(const std::string & label, const Status & st, Kind kind,
                 const std::string & reason = std::string()) {
    CHECK_MSG(st.kind == kind,
              label + ": kind got " + st.token() + " expected " +
                      status_token(kind, reason));
    if (!reason.empty()) {
        CHECK_MSG(st.reason == reason,
                  label + ": reason got '" + st.reason + "' expected '" +
                          reason + "'");
    }
}

void expect_token_prefix(const std::string & label, const Status & st,
                         const char * prefix) {
    const std::string tok = st.token();
    CHECK_MSG(tok.rfind(prefix, 0) == 0,
              label + ": token '" + tok + "' expected prefix '" + prefix + "'");
}

std::string make_profile_doc(const std::string & settings_json) {
    const std::string json =
            std::string("{\"schema_version\":1,\"settings\":") + settings_json +
            "}";
    auto out = cyber_llama::runtime_profiles::parse_document_json(json);
    if (!out.ok) {
        std::fprintf(stderr, "profile doc parse failed: %s\n",
                     out.error.token.c_str());
        return std::string();
    }
    return json;
}

bool parse_doc(const std::string & json,
               cyber_llama::runtime_profiles::Document & doc) {
    auto out = cyber_llama::runtime_profiles::parse_document_json(json);
    if (!out.ok) return false;
    doc = out.value;
    return true;
}

std::vector<float> make_block(uint32_t tokens, uint32_t dim, uint64_t seed,
                              float shift = 0.0f) {
    std::vector<float> out(size_t(tokens) * size_t(dim), 0.0f);
    for (uint32_t t = 0; t < tokens; ++t) {
        for (uint32_t d = 0; d < dim; ++d) {
            const size_t i = size_t(t) * size_t(dim) + d;
            const double x = double(t + 1u) * 0.17 + double(d + 1u) * 0.31 +
                             double(seed % 17u) * 0.05;
            out[i] = static_cast<float>(
                    std::sin(x) + double(shift) * 0.05 * std::cos(x * 0.7));
        }
    }
    return out;
}

std::vector<uint8_t> floats_to_bytes(const std::vector<float> & values) {
    std::vector<uint8_t> out(values.size() * sizeof(float), 0u);
    if (!values.empty()) {
        std::memcpy(out.data(), values.data(), out.size());
    }
    return out;
}

double bytes_relative_error(const std::vector<uint8_t> & ref,
                            const std::vector<uint8_t> & got) {
    if (ref.size() != got.size() || (ref.size() % sizeof(float)) != 0u) {
        return std::numeric_limits<double>::infinity();
    }
    const size_t n = ref.size() / sizeof(float);
    double num = 0.0;
    double den = 0.0;
    for (size_t i = 0; i < n; ++i) {
        float a = 0.0f;
        float b = 0.0f;
        std::memcpy(&a, ref.data() + i * sizeof(float), sizeof(float));
        std::memcpy(&b, got.data() + i * sizeof(float), sizeof(float));
        const double av = double(a);
        const double bv = double(b);
        const double d = av - bv;
        num += d * d;
        den += av * av;
    }
    if (!(den > 0.0)) return num == 0.0 ? 0.0 : std::numeric_limits<double>::infinity();
    return std::sqrt(num / den);
}

std::vector<float> low_rank_block(uint32_t tokens, uint32_t dim, uint64_t tag) {
    std::vector<float> out(size_t(tokens) * size_t(dim), 0.0f);
    const double phase = 0.21 + 0.07 * double(tag % 7u);
    for (uint32_t t = 0; t < tokens; ++t) {
        for (uint32_t d = 0; d < dim; ++d) {
            const double r0 = std::cos(double(t + 1u) * phase) *
                              std::sin(double(d + 1u) * 0.33);
            const double r1 = 0.6 * std::sin(double(t + 1u) * 0.19) *
                              std::cos(double(d + 1u) * 0.57);
            const double noise = 0.002 * std::sin(double(t * 13u + d * 7u + tag));
            out[size_t(t) * dim + d] = static_cast<float>(r0 + r1 + noise);
        }
    }
    return out;
}

// -----------------------------------------------------------------------------
// Tests
// -----------------------------------------------------------------------------

void test_metadata_status_controls() {
    CHECK(std::string(execution_class()) == "classical-cpu-deterministic");
    CHECK(std::string(scope_note()).find("no-quantum") != std::string::npos);
    CHECK(std::string(module_version()).rfind("R364", 0) == 0);

    CHECK(make_ok().ok() && make_ok().token() == "OK");
    CHECK(make_nodata("x").nodata() &&
          make_nodata("x").token() == "NODATA:x");
    CHECK(make_rejected("y").red() &&
          make_rejected("y").token() == "RED:y");
    CHECK(make_nodata("").token() == "NODATA:unspecified");
    CHECK(make_rejected("").token() == "RED:unspecified");

    CHECK(std::string(control_mode_name(ControlMode::Guarded)) == "guarded");
    CHECK(std::string(control_mode_name(ControlMode::ConfigOnly)) == "config-only");
    CHECK(std::string(control_mode_name(ControlMode::Static)) == "static");
    CHECK(std::string(control_mode_name(ControlMode::Unmanaged)) == "unmanaged");
    CHECK(control_is_matched(ControlMode::ConfigOnly));
    CHECK(control_is_matched(ControlMode::Static));
    CHECK(control_is_matched(ControlMode::Unmanaged));
    CHECK(!control_is_matched(ControlMode::Guarded));
    CHECK(control_is_unmanaged(ControlMode::Unmanaged));
    CHECK(!control_is_unmanaged(ControlMode::Guarded));
}

void test_bridge_config_validation() {
    BridgeConfig cfg;
    std::string why;
    CHECK(validate_bridge_config(cfg, &why).ok() && why == "OK");

    BridgeConfig bad = cfg;
    bad.max_relative_error = 0.26;
    Status st = validate_bridge_config(bad, &why);
    CHECK(st.red() && st.reason == "over-budget:error-gate");

    bad = cfg;
    bad.max_kv_ratio = 1.2501;
    st = validate_bridge_config(bad, &why);
    CHECK(st.red() && st.reason == "over-budget:kv-ratio");

    bad = cfg;
    bad.max_kv_ratio = 1.25;
    CHECK(validate_bridge_config(bad, &why).ok());

    bad = cfg;
    bad.layers = 0;
    st = validate_bridge_config(bad, &why);
    CHECK(st.red() && st.reason == "invalid-argument:geometry");

    bad = cfg;
    bad.tokens = 63;
    st = validate_bridge_config(bad, &why);
    CHECK(st.red() && st.reason == "invalid-argument:page-shape");

    bad = cfg;
    bad.max_hot_bytes = 0;
    st = validate_bridge_config(bad, &why);
    CHECK(st.red() && st.reason == "invalid-argument:hot-bytes");

    bad = cfg;
    bad.global_byte_ratio = std::numeric_limits<double>::quiet_NaN();
    st = validate_bridge_config(bad, &why);
    CHECK(st.red());

    bad = cfg;
    bad.max_kv_ratio = std::numeric_limits<double>::quiet_NaN();
    st = validate_bridge_config(bad, &why);
    CHECK(st.red());

    bad = cfg;
    bad.pinned_lossless = {cyber_llama::kvap::KvPolicyUnitId{9u, 0u}};
    st = validate_bridge_config(bad, &why);
    CHECK(st.red() && st.reason == "invalid-argument:pinned-lossless");
}

void test_default_lossless_and_no_compression_controls() {
    BridgeRequest req;
    ResolvedBridgeConfig def = resolve_bridge_config(req);
    expect_ok("default-resolve", def.status);
    CHECK(def.control == ControlMode::Guarded);
    CHECK(def.has_runtime_profile == false);
    CHECK(def.no_compression == false);
    CHECK(def.lossless == true);
    CHECK(def.server_config.codec == Codec::Ckv2);
    CHECK(def.kv.sha256 ==
          cyber_llama::serverkv::config_sha256(
                  cyber_llama::serverkv::default_kv_config()));
    CHECK(def.policy.codec == KvCodecPolicy::Ckv2Lossless);
    CHECK(def.policy.min_compression_ratio == 1.05);
    CHECK(def.policy.fallback_to_ckv2 == false);
    CHECK(def.runtime_codec_ids.size() == 1u &&
          def.runtime_codec_ids[0] == "identity_fp32");
    CHECK(def.primary_runtime_codec == "identity_fp32");
    CHECK(def.runtime.deletion_free == true);
    CHECK(def.runtime.max_relative_error == 0.0);
    CHECK(def.quiet_token == "OK");
    CHECK(def.canonical_json.find("\"server_kv_config\"") != std::string::npos);
    CHECK(def.sha256.size() == 64u);
    CHECK(def.policy_sha256.size() == 64u);
    CHECK(def.runtime_config_sha256.size() == 64u);
    std::string reason;
    CHECK(verify_resolved_bridge_receipt(def, &reason) && reason == "OK");

    // Determinism.
    ResolvedBridgeConfig def2 = resolve_bridge_config(req);
    CHECK(def2.canonical_json == def.canonical_json);
    CHECK(def2.sha256 == def.sha256);
    CHECK(def2.policy_sha256 == def.policy_sha256);

    // No-compression control: codec=none maps to the same lossless runtime
    // identity lane but a distinct canonical config receipt.
    BridgeRequest none_req;
    none_req.options = {"codec=none"};
    ResolvedBridgeConfig none = resolve_bridge_config(none_req);
    expect_ok("none-resolve", none.status);
    CHECK(none.no_compression == true);
    CHECK(none.lossless == true);
    CHECK(none.server_config.codec == Codec::None);
    CHECK(none.kv.sha256 ==
          cyber_llama::serverkv::config_sha256(
                  cyber_llama::serverkv::no_compression_kv_config()));
    CHECK(none.policy.min_compression_ratio == 1.0);
    CHECK(none.runtime_codec_ids.size() == 1u &&
          none.runtime_codec_ids[0] == "identity_fp32");
    CHECK(none.sha256 != def.sha256);
    CHECK(none.canonical_json != def.canonical_json);
    CHECK(verify_resolved_bridge_receipt(none, &reason) && reason == "OK");

    // Matched default/none arms from server_kv_options agree field-for-field.
    auto controls = cyber_llama::serverkv::make_matched_kv_controls();
    CHECK(def.kv.sha256 == cyber_llama::serverkv::config_sha256(controls.default_arm));
    CHECK(none.kv.sha256 ==
          cyber_llama::serverkv::config_sha256(controls.no_compression_arm));

    // Both controls are bit-identical lossless through the runtime lane.
    for (int arm = 0; arm < 2; ++arm) {
        BridgeRequest rq;
        if (arm == 1) rq.options = {"codec=none"};
        CreateResult cr = ServerKvRuntimeBridge::create(rq);
        expect_ok(arm == 0 ? "default-create" : "none-create", cr.status);
        CHECK(cr.bridge != nullptr);
        if (!cr.bridge) continue;
        ServerKvRuntimeBridge & bridge = *cr.bridge;
        const std::vector<float> keys = make_block(32, 8, 5);
        const std::vector<float> values = make_block(32, 8, 9, 1.0f);
        BridgeStoreResult sr =
                bridge.store_page(0, 0, 0, keys, values, false, false, false);
        expect_ok("lossless-store", sr.status);
        CHECK(sr.runtime.lossless);
        CHECK(sr.runtime.codec_id == "identity_fp32");
        CHECK(sr.runtime.rel_error == 0.0);
        BridgeGetResult gr = bridge.get_page(0, 0, 0);
        expect_ok("lossless-get", gr.status);
        CHECK(gr.runtime.keys == keys);
        CHECK(gr.runtime.values == values);
        CHECK(gr.runtime.miss && gr.runtime.fault && gr.runtime.decompressed);
        CHECK(std::memcmp(gr.runtime.keys.data(), keys.data(),
                          keys.size() * sizeof(float)) == 0);
        CHECK(std::memcmp(gr.runtime.values.data(), values.data(),
                          values.size() * sizeof(float)) == 0);
    }
}

void test_codec_mapping_matrix() {
    struct Case {
        const char * label;
        std::vector<std::string> options;
        KvCodecPolicy expected_policy;
        std::string expected_primary;
        std::vector<std::string> expected_codecs;
        bool lossless;
        bool no_compression;
    };
    const std::vector<Case> cases = {
        {"lossless", {"codec=lossless"}, KvCodecPolicy::Ckv2Lossless,
         "identity_fp32", {"identity_fp32"}, true, false},
        {"ckv2", {"codec=ckv2"}, KvCodecPolicy::Ckv2Lossless,
         "identity_fp32", {"identity_fp32"}, true, false},
        {"none", {"codec=none"}, KvCodecPolicy::Ckv2Lossless,
         "identity_fp32", {"identity_fp32"}, true, true},
        {"kvre", {"codec=kv-rot-entropy", "bits=4", "block=32",
                  "error_budget=0.25", "fallback=on"},
         KvCodecPolicy::KvRotEntropy, "kvre_fixed4",
         {"kvre_fixed4", "identity_fp32"}, false, false},
        {"kvmp", {"codec=kv-mixed-precision", "block=64", "error_budget=0.25",
                  "fallback=on"},
         KvCodecPolicy::KvMixedPrecision, "kvmp_b4",
         {"kvmp_b4", "identity_fp32"}, false, false},
        {"kvmp-tight", {"codec=kv-mixed-precision", "block=64",
                        "error_budget=0.04"},
         KvCodecPolicy::KvMixedPrecision, "kvmp_b8", {"kvmp_b8"}, false,
         false},
        {"kvql", {"codec=kvql", "bits=4", "block=32", "error_budget=0.25"},
         KvCodecPolicy::KvQuantLadder, "kvql_rot4", {"kvql_rot4"}, false, false},
        {"astr", {"codec=astr", "rank=8", "bits=8", "block=32",
                  "error_budget=0.25", "fallback=on"},
         KvCodecPolicy::AstrSpectralTensor, "astr_r8",
         {"astr_r8", "identity_fp32"}, false, false},
        {"shard", {"codec=shard", "rank=8", "bits=4", "block=32",
                   "error_budget=0.25", "fallback=on"},
         KvCodecPolicy::ShardKv, "shard_r4", {"shard_r4", "identity_fp32"},
         false, false},
        {"stack", {"codec=stack", "stack=kvql,astr,shard,lossless",
                   "bits=4", "rank=8", "block=32", "error_budget=0.25",
                   "fallback=on"},
         KvCodecPolicy::ComposedStack, "kvql_rot4",
         {"kvql_rot4", "astr_r4", "shard_r4", "identity_fp32"}, false, false},
    };

    for (const Case & c : cases) {
        BridgeRequest req;
        req.options = c.options;
        ResolvedBridgeConfig r = resolve_bridge_config(req);
        expect_ok(std::string("map-") + c.label, r.status);
        CHECK_MSG(r.policy.codec == c.expected_policy, c.label);
        CHECK_MSG(horizon::validate_kv_codec_policy(r.policy) ==
                          horizon::KvCodecStatus::Ok,
                  c.label);
        CHECK_MSG(r.primary_runtime_codec == c.expected_primary, c.label);
        CHECK_MSG(r.runtime_codec_ids == c.expected_codecs,
                  std::string(c.label) + " runtime ids mismatch");
        CHECK_MSG(r.lossless == c.lossless, c.label);
        CHECK_MSG(r.no_compression == c.no_compression, c.label);
        std::string why;
        CHECK_MSG(verify_resolved_bridge_receipt(r, &why) && why == "OK",
                  std::string(c.label) + " receipt");
        // Alias determinism for the R284 KVRE/KVMP names.
        if (std::string(c.label) == "kvre") {
            BridgeRequest alias;
            alias.options = {"codec=rotentropy", "bits=4", "block=32",
                             "error_budget=0.25", "fallback=on"};
            ResolvedBridgeConfig ar = resolve_bridge_config(alias);
            expect_ok("kvre-alias", ar.status);
            CHECK(ar.kv.sha256 == r.kv.sha256);
            CHECK(ar.policy_sha256 == r.policy_sha256);
        }
        if (std::string(c.label) == "kvmp") {
            BridgeRequest alias;
            alias.options = {"codec=mixedprec", "block=64",
                             "error_budget=0.25", "fallback=on"};
            ResolvedBridgeConfig ar = resolve_bridge_config(alias);
            expect_ok("kvmp-alias", ar.status);
            CHECK(ar.kv.sha256 == r.kv.sha256);
            CHECK(ar.policy_sha256 == r.policy_sha256);
        }
    }
}

void test_policy_roundtrip_long_horizon() {
    struct Case {
        const char * label;
        std::vector<std::string> options;
        uint32_t tokens;
        uint32_t dim;
    };
    const std::vector<Case> cases = {
        {"ckv2-default", {}, 32, 8},
        {"kvre", {"codec=rotentropy", "bits=8", "block=32",
                  "error_budget=0.25", "fallback=on"}, 32, 8},
        {"kvmp", {"codec=mixedprec", "block=64", "error_budget=0.25",
                  "fallback=on"}, 32, 8},
        {"kvql", {"codec=kvql", "bits=8", "block=32", "error_budget=0.25"},
         32, 8},
        {"astr", {"codec=astr", "rank=8", "bits=8", "block=32",
                  "error_budget=0.25", "fallback=on"}, 32, 8},
        {"shard", {"codec=shard", "rank=8", "bits=8", "block=32",
                   "error_budget=0.25", "fallback=on"}, 32, 8},
        {"stack", {"codec=stack", "stack=kvql,shard,lossless", "bits=8",
                   "rank=8", "block=32", "error_budget=0.25", "fallback=on"},
         32, 8},
    };
    for (size_t i = 0; i < cases.size(); ++i) {
        const Case & c = cases[i];
        BridgeRequest req;
        req.options = c.options;
        ResolvedBridgeConfig r = resolve_bridge_config(req);
        expect_ok(std::string("policy-resolve-") + c.label, r.status);
        CHECK_MSG(horizon::validate_kv_codec_policy(r.policy) ==
                          horizon::KvCodecStatus::Ok,
                  c.label);
        const std::vector<float> block =
                low_rank_block(c.tokens, c.dim, uint64_t(i + 1u));
        const std::vector<uint8_t> raw = floats_to_bytes(block);
        std::vector<uint8_t> wire;
        horizon::KvCodecBlockStats stats;
        const horizon::KvCodecStatus cs = horizon::compress_kv_block_policy(
                r.policy, raw.data(), raw.size(), c.tokens, wire, &stats);
        CHECK_MSG(cs == horizon::KvCodecStatus::Ok,
                  std::string(c.label) + " compress status=" +
                          std::to_string(static_cast<int>(cs)) + " reason=" +
                          horizon::kv_codec_status_reason(cs));
        if (cs != horizon::KvCodecStatus::Ok) continue;
        CHECK_MSG(!wire.empty(), c.label);
        CHECK_MSG(stats.rel_frobenius_error <= r.policy.max_relative_error + 1e-9 ||
                          stats.lossless,
                  std::string(c.label) + " error bound");
        std::vector<uint8_t> restored;
        const horizon::KvCodecStatus rs =
                horizon::restore_kv_block_policy(wire.data(), wire.size(),
                                                 restored, nullptr);
        CHECK_MSG(rs == horizon::KvCodecStatus::Ok, std::string(c.label) + " restore");
        CHECK_MSG(restored.size() == raw.size(), std::string(c.label) + " raw size");
        if (restored.size() != raw.size()) continue;
        if (std::string(c.label) == "ckv2-default") {
            CHECK(stats.lossless && restored == raw);
            CHECK(std::memcmp(restored.data(), raw.data(), raw.size()) == 0);
        } else {
            const double rel = bytes_relative_error(raw, restored);
            CHECK_MSG(std::isfinite(rel) &&
                              rel <= r.policy.max_relative_error + 1e-9,
                      std::string(c.label) + " restored error");
        }
        // Tamper any non-lossless wire fails closed.
        if (std::string(c.label) != "ckv2-default" && !wire.empty()) {
            std::vector<uint8_t> bad = wire;
            bad[bad.size() / 2] ^= 0xffu;
            std::vector<uint8_t> out;
            const horizon::KvCodecStatus bs =
                    horizon::restore_kv_block_policy(bad.data(), bad.size(),
                                                     out, nullptr);
            CHECK_MSG(bs != horizon::KvCodecStatus::Ok,
                      std::string(c.label) + " tampered wire accepted");
            CHECK_MSG(out.empty(), std::string(c.label) + " tampered restore must clear out");
        }
    }
}

void test_runtime_profile_quiet_and_mapping() {
    const std::string quiet_json = make_profile_doc(
            "{\"scheduler.quiet_start_hour\":21,"
            "\"scheduler.quiet_end_hour\":9}");
    CHECK(!quiet_json.empty());
    cyber_llama::runtime_profiles::Document quiet_doc;
    CHECK(parse_doc(quiet_json, quiet_doc));

    BridgeRequest req;
    req.use_runtime_profile = true;
    req.runtime_document = quiet_doc;
    req.local_hour = 23;
    ResolvedBridgeConfig denied = resolve_bridge_config(req);
    expect_kind("quiet-denied", denied.status, Kind::NoData,
                "local-model-forbidden-quiet-hours");
    CHECK(denied.sha256.empty() && denied.canonical_json.empty());

    req.local_hour = 12;
    ResolvedBridgeConfig allowed = resolve_bridge_config(req);
    expect_ok("quiet-allowed", allowed.status);
    CHECK(allowed.has_runtime_profile);
    CHECK(allowed.quiet_token == "OK");
    CHECK(allowed.quiet.in_quiet_window == false);
    CHECK(allowed.sha256.size() == 64u);
    CHECK(allowed.runtime_profile.receipt_sha256.size() == 64u);

    // Invalid hour is typed NODATA.
    req.local_hour = 24;
    ResolvedBridgeConfig bad_hour = resolve_bridge_config(req);
    expect_kind("quiet-invalid-hour", bad_hour.status, Kind::NoData,
                "invalid-local-hour");

    // Runtime profile kv.* settings feed the typed server config and policy.
    const std::string kv_json = make_profile_doc(
            "{\"kv.codec\":\"shard\",\"kv.bits\":4,\"kv.rank\":8,"
            "\"kv.block\":32,\"kv.error_budget\":0.25,\"kv.fallback\":true}");
    CHECK(!kv_json.empty());
    cyber_llama::runtime_profiles::Document kv_doc;
    CHECK(parse_doc(kv_json, kv_doc));
    BridgeRequest kv_req;
    kv_req.use_runtime_profile = true;
    kv_req.runtime_document = kv_doc;
    kv_req.local_hour = 12;
    ResolvedBridgeConfig mapped = resolve_bridge_config(kv_req);
    expect_ok("runtime-profile-kv", mapped.status);
    CHECK(mapped.runtime_profile_contributed);
    CHECK(mapped.server_config.codec == Codec::Shard);
    CHECK(mapped.server_config.bits == 4u);
    CHECK(mapped.server_config.rank == 8u);
    CHECK(mapped.server_config.block == 32u);
    CHECK(mapped.policy.codec == KvCodecPolicy::ShardKv);
    CHECK(mapped.primary_runtime_codec == "shard_r4");
    std::string why;
    CHECK(verify_resolved_bridge_receipt(mapped, &why) && why == "OK");

    // Server env/request override the runtime profile kv.* layer.
    BridgeRequest override_req = kv_req;
    override_req.options = {"codec=shard", "bits=8"};
    ResolvedBridgeConfig ov = resolve_bridge_config(override_req);
    expect_ok("runtime-profile-override", ov.status);
    CHECK(ov.server_config.codec == Codec::Shard);
    CHECK(ov.server_config.bits == 8u);
    CHECK(ov.primary_runtime_codec == "shard_r8");
    CHECK(ov.sha256 != mapped.sha256);

    // Runtime profile loop KV ratio > bridge gate fails closed.
    const std::string ratio_json = make_profile_doc(
            "{\"loop.max_kv_ratio\":1.25}");
    CHECK(!ratio_json.empty());
    cyber_llama::runtime_profiles::Document ratio_doc;
    CHECK(parse_doc(ratio_json, ratio_doc));
    BridgeRequest ratio_req;
    ratio_req.use_runtime_profile = true;
    ratio_req.runtime_document = ratio_doc;
    ratio_req.local_hour = 12;
    BridgeConfig ratio_cfg;
    ratio_cfg.max_kv_ratio = 1.1;
    ResolvedBridgeConfig ratio_res = resolve_bridge_config(ratio_req, ratio_cfg);
    expect_kind("runtime-profile-kv-ratio", ratio_res.status, Kind::Red,
                "kv-ratio-exceeded");

    // Runtime profile kv.error_budget > bridge error gate fails closed.
    const std::string budget_json = make_profile_doc(
            "{\"kv.codec\":\"kvql\",\"kv.bits\":4,\"kv.block\":32,"
            "\"kv.error_budget\":0.2}");
    CHECK(!budget_json.empty());
    cyber_llama::runtime_profiles::Document budget_doc;
    CHECK(parse_doc(budget_json, budget_doc));
    BridgeRequest budget_req;
    budget_req.use_runtime_profile = true;
    budget_req.runtime_document = budget_doc;
    budget_req.local_hour = 12;
    BridgeConfig budget_cfg;
    budget_cfg.max_relative_error = 0.1;
    ResolvedBridgeConfig budget_res =
            resolve_bridge_config(budget_req, budget_cfg);
    expect_kind("runtime-profile-error-gate", budget_res.status, Kind::Red,
                "error-budget-exceeded");
}

void test_plan_and_synthetic_validation() {
    BridgeRequest req;
    BridgeConfig cfg;
    ResolvedBridgeConfig resolved = resolve_bridge_config(req, cfg);
    expect_ok("plan-resolve", resolved.status);

    BridgePlan plan = build_bridge_plan(resolved, cfg);
    expect_ok("plan-build", plan.status);
    CHECK(plan.fixture_label == "SYNTHETIC");
    CHECK(plan.data_provenance.rfind("SYNTHETIC", 0) == 0);
    CHECK(plan.query_provenance.rfind("SYNTHETIC", 0) == 0);
    CHECK(plan.plan.status.ok());
    CHECK(plan.plan.units == cfg.layers * cfg.heads);
    CHECK(plan.plan.assignments.size() == plan.plan.units);
    CHECK(plan.plan.budget_satisfied);
    CHECK(plan.plan.planned_bytes <= plan.plan.budget_bytes);
    CHECK(plan.plan_sha256.size() == 64u);
    CHECK(plan.plan_receipt_sha256.size() == 64u);
    CHECK(plan.sha256.size() == 64u);
    std::string why;
    CHECK(verify_bridge_plan(plan, &why) && why == "OK");

    // Per-layer/kv plan exposes each unit assignment.
    for (uint32_t h = 0; h < cfg.heads; ++h) {
        CHECK(plan_assignment_codec(plan.plan, 0, h) == "identity_fp32");
    }
    const std::vector<std::string> layer0 = plan_layer_codecs(plan.plan, 0);
    CHECK(layer0.size() == cfg.heads);
    for (const std::string & id : layer0) CHECK(id == "identity_fp32");
    CHECK(plan_assignment_codec(plan.plan, 9, 9).empty());

    // Determinism of plan.
    BridgePlan plan2 = build_bridge_plan(resolved, cfg);
    CHECK(plan2.status.ok());
    CHECK(plan2.plan_sha256 == plan.plan_sha256);
    CHECK(plan2.plan_receipt_sha256 == plan.plan_receipt_sha256);
    CHECK(plan2.sha256 == plan.sha256);

    // Synthetic stored-page validation.
    SyntheticValidationReport rep = run_synthetic_validation(req, cfg);
    expect_ok("synthetic-default", rep.status);
    CHECK(rep.fixture_label == "SYNTHETIC");
    CHECK(rep.data_provenance.rfind("SYNTHETIC", 0) == 0);
    CHECK(rep.plan_verified && rep.receipt_verified && rep.lossless_exact);
    CHECK(rep.cache_state_digest_present);
    CHECK(rep.cache_state_digest.size() == 64u);
    CHECK(rep.receipt_sha256.size() == 64u);
    CHECK(rep.pages_per_unit == 2u);
    CHECK(rep.units == 4u);
    CHECK(rep.pages_stored == 8u);
    CHECK(rep.pages_retrieved == 12u); // cold miss + hot hit on page 0, prefetched hit page 1
    CHECK(rep.hits == 8u);
    CHECK(rep.misses == 4u);
    CHECK(rep.pinned_pages == 4u);
    CHECK(rep.prefetch_fills == 4u);
    CHECK(rep.max_observed_rel_error == 0.0);
    CHECK(rep.modeled_ticks > 0u);

    SyntheticValidationReport rep2 = run_synthetic_validation(req, cfg);
    CHECK(rep2.status.ok());
    CHECK(rep2.receipt_sha256 == rep.receipt_sha256);
    CHECK(rep2.cache_state_digest == rep.cache_state_digest);
    CHECK(rep2.plan_sha256 == rep.plan_sha256);
    CHECK(rep2.modeled_ticks == rep.modeled_ticks);
    CHECK(rep2.hits == rep.hits && rep2.misses == rep.misses);
}

void test_cache_ops_roundtrip_prefetch_pin() {
    BridgeRequest req;
    BridgeConfig cfg;
    CreateResult cr = ServerKvRuntimeBridge::create(req, cfg);
    expect_ok("cache-create", cr.status);
    CHECK(cr.bridge != nullptr);
    if (!cr.bridge) return;
    ServerKvRuntimeBridge & bridge = *cr.bridge;
    CHECK(bridge.layers() == 1u && bridge.heads() == 4u);
    CHECK(bridge.tokens() == 64u && bridge.dim() == 8u);
    CHECK(bridge.pages_per_unit() == 2u);
    CHECK(bridge.control() == ControlMode::Guarded);
    CHECK(bridge.codec_for_unit(0, 0) == "identity_fp32");
    CHECK(bridge.codec_for_unit(99, 0).empty());
    CHECK(bridge.access_gate().ok());
    CHECK(bridge.quiet_gate().ok());

    const std::vector<float> keys0 = make_block(32, 8, 3);
    const std::vector<float> values0 = make_block(32, 8, 7, 1.0f);
    BridgeStoreResult sr0 =
            bridge.store_page(0, 1, 0, keys0, values0, false, false, false);
    expect_ok("store-0", sr0.status);
    CHECK(!sr0.runtime.replaced);
    CHECK(sr0.runtime.codec_id == "identity_fp32");
    CHECK(sr0.runtime.lossless);
    CHECK(sr0.runtime.tokens == 32u && sr0.runtime.dim == 8u);
    CHECK(sr0.runtime.raw_bytes == 32u * 8u * 2u * 4u);
    CHECK(sr0.runtime.envelope_bytes > sr0.runtime.raw_bytes);
    CHECK(sr0.runtime.envelope_sha256.size() == 64u);
    CHECK(bridge.contains(0, 1, 0));

    // Duplicate store rejected unless replace=true.
    BridgeStoreResult dup =
            bridge.store_page(0, 1, 0, keys0, values0, false, false, false);
    expect_kind("duplicate-store", dup.status, Kind::Red, "duplicate-page");
    BridgeStoreResult rep =
            bridge.store_page(0, 1, 0, keys0, values0, false, false, true);
    expect_ok("replace-store", rep.status);
    CHECK(rep.runtime.replaced);

    // Cold miss -> decompress, then hot hit.
    BridgeGetResult g1 = bridge.get_page(0, 1, 0);
    expect_ok("get-cold", g1.status);
    CHECK(g1.runtime.miss && g1.runtime.fault && g1.runtime.decompressed);
    CHECK(g1.runtime.keys == keys0 && g1.runtime.values == values0);
    BridgeGetResult g2 = bridge.get_page(0, 1, 0);
    expect_ok("get-hot", g2.status);
    CHECK(g2.runtime.hit && !g2.runtime.miss);
    CHECK(g2.runtime.modeled_ticks == 1u);

    // Second page prefetched then served as a hit with prefetched flag.
    const std::vector<float> keys1 = make_block(32, 8, 11);
    const std::vector<float> values1 = make_block(32, 8, 13, 1.0f);
    expect_ok("store-1",
              bridge.store_page(0, 1, 1, keys1, values1, false, false, false)
                      .status);
    const uint64_t prefetch_before = bridge.metrics().prefetch_fills;
    expect_ok("prefetch-1", bridge.prefetch_page(0, 1, 1));
    CHECK(bridge.metrics().prefetch_fills == prefetch_before + 1u);
    BridgeGetResult gp = bridge.get_page(0, 1, 1);
    expect_ok("get-prefetched", gp.status);
    CHECK(gp.runtime.hit);
    CHECK(gp.runtime.prefetched);
    CHECK(gp.runtime.keys == keys1 && gp.runtime.values == values1);
    const uint64_t used_before = bridge.metrics().prefetch_used;
    BridgeGetResult gp2 = bridge.get_page(0, 1, 1);
    expect_ok("get-after-prefetch", gp2.status);
    CHECK(bridge.metrics().prefetch_used == used_before);

    // Pin / unpin / attention-critical.
    expect_ok("pin", bridge.pin_page(0, 1, 0));
    kvrt::PageInfo info;
    expect_ok("page-info", bridge.page_info(0, 1, 0, info));
    CHECK(info.pinned);
    CHECK(info.pin_count >= 1u);
    CHECK(info.owner.tenant == req.tenant);
    CHECK(info.owner.session == req.session);
    CHECK(info.codec_id == "identity_fp32");
    expect_ok("unpin", bridge.unpin_page(0, 1, 0));
    expect_ok("critical-on", bridge.set_attention_critical(0, 1, 0, true));
    expect_ok("page-info-critical", bridge.page_info(0, 1, 0, info));
    CHECK(info.attention_critical);
    expect_ok("critical-off", bridge.set_attention_critical(0, 1, 0, false));

    // clear_hot retains cold records.
    expect_ok("clear-hot", bridge.clear_hot());
    CHECK(bridge.contains(0, 1, 0));

    // Shared-prefix lookahead prefetch: base page 0 prefetches lookahead page 1.
    uint32_t prefetched = 0u;
    expect_ok("lookahead",
              bridge.prefetch_lookahead(0, 1, 0, 1, &prefetched));
    CHECK(prefetched == 1u);
    BridgeGetResult map_get = bridge.get_page(0, 1, 1);
    expect_ok("get-lookahead", map_get.status);
    CHECK(map_get.runtime.hit);

    // Receipt binds config + plan + cache state.
    const BridgeReceipt receipt = bridge.receipt();
    std::string why;
    CHECK(verify_bridge_receipt(receipt, &why) && why == "OK");
    CHECK(bridge.verify_receipt(receipt, &why) && why == "OK");
    CHECK(receipt.config_sha256 == bridge.resolved().sha256);
    CHECK(receipt.plan_sha256 == bridge.bridge_plan().plan_sha256);
    CHECK(receipt.cache_state_digest == bridge.state_digest());
    CHECK(receipt.control == "guarded");
    CHECK(receipt.gates_enforced);
    CHECK(receipt.access_ok);
    CHECK(receipt.deletion_free);
    CHECK(receipt.quiet_token == "OK");
    CHECK(receipt.sha256.size() == 64u);

    // Out-of-range page / unknown unit keys fail closed.
    BridgeGetResult bad = bridge.get_page(0, 1, 9);
    CHECK(bad.status.red());
}

void test_rejections_unsupported_unsafe_secret_overbudget() {
    std::string why;
    auto check_resolve = [&](const char * label,
                             const std::vector<std::string> & opts,
                             Kind kind, const char * reason) {
        BridgeRequest req;
        req.options = opts;
        ResolvedBridgeConfig r = resolve_bridge_config(req);
        expect_kind(label, r.status, kind, reason);
        CHECK_MSG(r.canonical_json.empty() && r.sha256.empty(),
                  std::string(label) + " no canonical on reject");
        CHECK_MSG(r.kv.canonical.empty() || !r.kv.ok(), std::string(label));
    };

    check_resolve("unsupported-bogus", {"codec=bogus"}, Kind::NoData,
                  "unsupported-codec");
    check_resolve("unsupported-tt", {"codec=tt", "rank=16", "bits=8"},
                  Kind::NoData, "unsupported-codec");
    check_resolve("unsupported-mps-runtime",
                  {"codec=mps", "rank=8", "error_budget=0.05"}, Kind::NoData,
                  "unsupported-runtime-codec");
    check_resolve("unsupported-kvec-runtime",
                  {"codec=kvec", "bits=8", "block=32", "error_budget=0.05"},
                  Kind::NoData, "unsupported-runtime-codec");
    check_resolve("unsupported-stack-runtime",
                  {"codec=stack", "stack=mps,lossless", "bits=8", "rank=8",
                   "block=32", "error_budget=0.05", "fallback=on"},
                  Kind::NoData, "unsupported-runtime-codec");
    check_resolve("unsafe-pinned-off",
                  {"codec=shard", "rank=8", "bits=4", "block=32",
                   "error_budget=0.05", "pinned=off"},
                  Kind::Red, "unsafe-config");
    check_resolve("unsafe-zero-budget",
                  {"codec=shard", "rank=8", "bits=4", "block=32",
                   "error_budget=0", "fallback=off"},
                  Kind::Red, "unsafe-config");
    check_resolve("overbudget-error-budget",
                  {"codec=shard", "rank=8", "bits=4", "block=32",
                   "error_budget=0.26"},
                  Kind::Red, "over-budget");
    check_resolve("conflict-kvql-bits",
                  {"codec=kvql", "bits=4", "block=3"},
                  Kind::Red, "unsupported-combination");
    check_resolve("conflict-duplicate",
                  {"codec=shard", "rank=8", "rank=9"},
                  Kind::Red, "duplicate-option");
    check_resolve("malformed-config",
                  {"codec=shard", "bits=notanumber"}, Kind::Red,
                  "invalid-value");
    check_resolve("secret-value",
                  {"codec=sk-live-r364-secret"}, Kind::Red, "secret-detected");
    check_resolve("unknown-option", {"bogus=1"}, Kind::NoData,
                  "unknown-option");

    // Secret never leaks into reason/token.
    BridgeRequest secret_req;
    secret_req.options = {"codec=shard", "rank=8", "api_key=sk-live-abc"};
    ResolvedBridgeConfig sr = resolve_bridge_config(secret_req);
    CHECK(sr.status.red());
    CHECK(sr.status.token().find("sk-live") == std::string::npos);
    CHECK(sr.canonical_json.find("sk-live") == std::string::npos);

    // Env injection and secret env names.
    BridgeRequest env_req;
    env_req.env = {{"CYBER_LLAMA_SERVER_KV_CODEC", "mps;rm -rf /"}};
    ResolvedBridgeConfig er = resolve_bridge_config(env_req);
    expect_kind("env-injection", er.status, Kind::Red, "env-injection");
    BridgeRequest env_secret;
    env_secret.env = {{"CYBER_LLAMA_SERVER_KV_API_KEY", "abc"}};
    ResolvedBridgeConfig esr = resolve_bridge_config(env_secret);
    expect_kind("env-secret-name", esr.status, Kind::Red, "secret-detected");

    // Bridge-config error gate below resolved error budget.
    BridgeRequest eb_req;
    eb_req.options = {"codec=kvql", "bits=4", "block=32",
                      "error_budget=0.2"};
    BridgeConfig eb_cfg;
    eb_cfg.max_relative_error = 0.1;
    ResolvedBridgeConfig ebr = resolve_bridge_config(eb_req, eb_cfg);
    expect_kind("error-gate-config", ebr.status, Kind::Red,
                "error-budget-exceeded");

    // Plan byte-budget gate.
    BridgeRequest plan_req;
    BridgeConfig tiny_plan;
    tiny_plan.max_plan_bytes = 1;
    ResolvedBridgeConfig pr = resolve_bridge_config(plan_req, tiny_plan);
    expect_ok("tiny-plan-resolve", pr.status);
    BridgePlan bp = build_bridge_plan(pr, tiny_plan);
    expect_kind("plan-overbudget", bp.status, Kind::Red, "over-budget");

    // Explicit planner byte budget too small fails plan typed RED.
    BridgeConfig tiny_budget;
    tiny_budget.byte_budget = 16;
    CreateResult tcr =
            ServerKvRuntimeBridge::create(plan_req, tiny_budget);
    CHECK(tcr.status.red());
    CHECK(tcr.bridge == nullptr);

    // Runtime cache config too small fails create typed RED.
    BridgeConfig tiny_cache;
    tiny_cache.max_hot_bytes = 64;
    CreateResult ccr = ServerKvRuntimeBridge::create(plan_req, tiny_cache);
    CHECK(ccr.status.red());
    CHECK(ccr.bridge == nullptr);

    // Unsupported bridge geometry.
    BridgeConfig bad_geom;
    bad_geom.tokens = 65;
    BridgeRequest ok_req;
    ResolvedBridgeConfig bgr = resolve_bridge_config(ok_req, bad_geom);
    expect_kind("bad-geometry", bgr.status, Kind::Red,
                "invalid-argument:page-shape");
}

void test_rights_latency_and_tamper() {
    BridgeRequest req;
    // Rights gate: missing right rejected.
    req.rights = cyber_llama::kvguard::kRightRead;
    ResolvedBridgeConfig rr = resolve_bridge_config(req);
    expect_kind("rights-missing", rr.status, Kind::Red,
                "rights-denied:insufficient");

    req.rights = cyber_llama::kvguard::kRightRead |
                 cyber_llama::kvguard::kRightDecode | (1ull << 20);
    ResolvedBridgeConfig ur = resolve_bridge_config(req);
    expect_kind("rights-unknown", ur.status, Kind::Red,
                "rights-denied:unknown-right");

    req.rights = cyber_llama::kvguard::kRightRead |
                 cyber_llama::kvguard::kRightDecode;
    req.tenant.clear();
    ResolvedBridgeConfig ir = resolve_bridge_config(req);
    CHECK(ir.status.red() && ir.status.reason.rfind("invalid-owner", 0) == 0);

    // Unmanaged observes but does not enforce the bridge rights gate; runtime
    // guard still denies the actual store (defense in depth).
    BridgeRequest rq = req;
    rq.tenant = "tenant-synthetic";
    rq.session = "session-synthetic";
    rq.rights = cyber_llama::kvguard::kRightRead;
    CreateResult uc = ServerKvRuntimeBridge::create(rq, BridgeConfig{},
                                                    ControlMode::Unmanaged);
    expect_ok("unmanaged-rights-create", uc.status);
    if (uc.bridge) {
        CHECK(!uc.bridge->resolved().gates_enforced);
        CHECK(uc.bridge->resolved().gate_bypassed);
        const std::vector<float> k = make_block(32, 8, 1);
        BridgeStoreResult sr = uc.bridge->store_page(0, 0, 0, k, k);
        CHECK(sr.status.red());
        expect_token_prefix("unmanaged-rights-store", sr.status,
                            "RED:rights-denied");
    }

    // Latency gate: cold fault exceeds 1 modeled tick, hot hit fits.
    BridgeRequest lreq;
    BridgeConfig lcfg;
    lcfg.latency_budget_ticks = 1;
    CreateResult lc = ServerKvRuntimeBridge::create(lreq, lcfg);
    expect_ok("latency-create", lc.status);
    if (lc.bridge) {
        ServerKvRuntimeBridge & b = *lc.bridge;
        const std::vector<float> k = make_block(32, 8, 2);
        const std::vector<float> v = make_block(32, 8, 4, 1.0f);
        expect_ok("latency-store", b.store_page(0, 0, 0, k, v).status);
        BridgeGetResult g = b.get_page(0, 0, 0);
        expect_kind("latency-cold", g.status, Kind::Red,
                    "latency-budget-exceeded");
        CHECK(g.runtime.miss);
        BridgeGetResult g2 = b.get_page(0, 0, 0);
        expect_ok("latency-hot", g2.status);
        CHECK(g2.runtime.hit);
    }

    // Cache envelope tamper fails closed.
    BridgeRequest treq;
    CreateResult tc = ServerKvRuntimeBridge::create(treq);
    expect_ok("tamper-create", tc.status);
    if (tc.bridge) {
        ServerKvRuntimeBridge & b = *tc.bridge;
        const std::vector<float> k = make_block(32, 8, 5);
        const std::vector<float> v = make_block(32, 8, 9, 1.0f);
        expect_ok("tamper-store", b.store_page(0, 0, 0, k, v).status);
        const std::vector<uint8_t> * env = b.debug_envelope(0, 0, 0);
        CHECK(env != nullptr && !env->empty());
        if (env != nullptr && !env->empty()) {
            std::vector<uint8_t> bad = *env;
            bad[bad.size() / 2] ^= 0xffu;
            CHECK(b.debug_replace_envelope(0, 0, 0, bad, false));
            BridgeGetResult g = b.get_page(0, 0, 0);
            CHECK(g.status.red());
            expect_token_prefix("envelope-tamper", g.status, "RED:tamper");
            CHECK(g.runtime.keys.empty() && g.runtime.values.empty());
        }
    }
}

void test_determinism_and_receipt_tamper() {
    BridgeRequest req;
    req.options = {"codec=stack", "stack=shard,astr,kvql,lossless",
                   "bits=4", "rank=8", "block=32", "error_budget=0.25",
                   "fallback=on"};
    BridgeConfig cfg;
    ResolvedBridgeConfig r1 = resolve_bridge_config(req, cfg);
    ResolvedBridgeConfig r2 = resolve_bridge_config(req, cfg);
    expect_ok("det-resolve-1", r1.status);
    expect_ok("det-resolve-2", r2.status);
    CHECK(r1.canonical_json == r2.canonical_json);
    CHECK(r1.sha256 == r2.sha256);
    CHECK(r1.policy_sha256 == r2.policy_sha256);
    CHECK(r1.runtime_config_sha256 == r2.runtime_config_sha256);

    std::string why;
    CHECK(verify_resolved_bridge_receipt(r1, &why) && why == "OK");
    ResolvedBridgeConfig tamper = r1;
    tamper.policy.min_compression_ratio += 0.01;
    CHECK(!verify_resolved_bridge_receipt(tamper, &why));
    CHECK(why == "RED:tamper");
    tamper = r1;
    tamper.canonical_json.push_back(' ');
    CHECK(!verify_resolved_bridge_receipt(tamper, &why));
    CHECK(why == "RED:tamper");
    tamper = r1;
    tamper.sha256[0] = tamper.sha256[0] == '0' ? '1' : '0';
    CHECK(!verify_resolved_bridge_receipt(tamper, &why));
    tamper = r1;
    tamper.kv.sha256[0] = tamper.kv.sha256[0] == '0' ? '1' : '0';
    CHECK(!verify_resolved_bridge_receipt(tamper, &why));

    BridgePlan p1 = build_bridge_plan(r1, cfg);
    expect_ok("det-plan", p1.status);
    BridgePlan p2 = build_bridge_plan(r2, cfg);
    CHECK(p1.plan_sha256 == p2.plan_sha256);
    CHECK(p1.sha256 == p2.sha256);
    CHECK(p1.plan_sha256 != "");
    CHECK(verify_bridge_plan(p1, &why) && why == "OK");
    BridgePlan pt = p1;
    pt.plan.assignments[0].codec_id = "red:tampered";
    CHECK(!verify_bridge_plan(pt, &why));
    CHECK(why == "RED:tamper");
    pt = p1;
    pt.plan_canonical_json.push_back('x');
    CHECK(!verify_bridge_plan(pt, &why));
    pt = p1;
    pt.canonical_json.push_back('x');
    CHECK(!verify_bridge_plan(pt, &why));
    pt = p1;
    pt.sha256[0] = pt.sha256[0] == '0' ? '1' : '0';
    CHECK(!verify_bridge_plan(pt, &why));

    SyntheticValidationReport a = run_synthetic_validation(req, cfg);
    SyntheticValidationReport b = run_synthetic_validation(req, cfg);
    expect_ok("det-run-a", a.status);
    expect_ok("det-run-b", b.status);
    CHECK(a.receipt_sha256 == b.receipt_sha256);
    CHECK(a.cache_state_digest == b.cache_state_digest);
    CHECK(a.plan_sha256 == b.plan_sha256);
    CHECK(a.status.ok());

    CreateResult c1 = ServerKvRuntimeBridge::create(req, cfg);
    CreateResult c2 = ServerKvRuntimeBridge::create(req, cfg);
    expect_ok("det-create-1", c1.status);
    expect_ok("det-create-2", c2.status);
    if (c1.bridge && c2.bridge) {
        const BridgeReceipt rc1 = c1.bridge->receipt();
        const BridgeReceipt rc2 = c2.bridge->receipt();
        CHECK(rc1.sha256 == rc2.sha256);
        CHECK(rc1.canonical_json == rc2.canonical_json);
        CHECK(verify_bridge_receipt(rc1, &why) && why == "OK");
        BridgeReceipt bad = rc1;
        bad.sha256[0] = bad.sha256[0] == '0' ? '1' : '0';
        CHECK(!verify_bridge_receipt(bad, &why));
        CHECK(why == "RED:tamper");
        bad = rc1;
        bad.canonical_json.push_back(' ');
        CHECK(!verify_bridge_receipt(bad, &why));
        bad = rc1;
        bad.cache_state_digest[0] =
                bad.cache_state_digest[0] == '0' ? '1' : '0';
        CHECK(!verify_bridge_receipt(bad, &why));
        // Stale receipt no longer matches the live cache state.
        const std::vector<float> k = make_block(32, 8, 21);
        expect_ok("stale-store",
                  c1.bridge->store_page(0, 0, 0, k, k).status);
        CHECK(!c1.bridge->verify_receipt(rc1, &why));
        CHECK(why == "RED:tamper");
        const BridgeReceipt fresh = c1.bridge->receipt();
        CHECK(c1.bridge->verify_receipt(fresh, &why) && why == "OK");
        CHECK(fresh.sha256 != rc1.sha256);
    }
}

void test_matched_controls() {
    // Matched config-only / static / unmanaged runtime controls over the same
    // resolved config and plan contract.
    BridgeRequest req;
    BridgeConfig cfg;
    req.options = {"codec=stack", "stack=shard,astr,kvql,lossless",
                   "bits=4", "rank=8", "block=32", "error_budget=0.25",
                   "fallback=on"};
    BridgeConfig scfg;
    scfg.byte_budget = 16384; // matched planner byte budget

    ResolvedBridgeConfig guarded_res =
            resolve_bridge_config(req, scfg, ControlMode::Guarded);
    expect_ok("matched-resolve", guarded_res.status);
    const std::string config_sha = guarded_res.sha256;

    std::string guarded_codecs;
    std::string config_only_codecs;
    std::string static_codecs;
    std::string guarded_receipts;

    for (int mode = 0; mode < 4; ++mode) {
        const ControlMode cm = static_cast<ControlMode>(mode);
        ResolvedBridgeConfig rr = resolve_bridge_config(req, scfg, cm);
        expect_ok(std::string("matched-resolve-") + control_mode_name(cm),
                  rr.status);
        CHECK_MSG(rr.sha256 == config_sha,
                  std::string(control_mode_name(cm)) +
                          " matched config sha must agree");
        CreateResult cr = ServerKvRuntimeBridge::create(req, scfg, cm);
        expect_ok(std::string("matched-create-") + control_mode_name(cm),
                  cr.status);
        CHECK(cr.bridge != nullptr);
        if (!cr.bridge) continue;
        ServerKvRuntimeBridge & b = *cr.bridge;
        CHECK(b.control() == cm);
        std::string joined;
        for (uint32_t h = 0; h < scfg.heads; ++h) {
            const std::string & id = b.codec_for_unit(0, h);
            CHECK_MSG(!id.empty(), control_mode_name(cm));
            CHECK_MSG(std::find(b.resolved().runtime_codec_ids.begin(),
                                b.resolved().runtime_codec_ids.end(), id) !=
                              b.resolved().runtime_codec_ids.end(),
                      std::string(control_mode_name(cm)) +
                              " codec not in runtime codec ids");
            if (h) joined.push_back(',');
            joined += id;
        }
        const BridgeReceipt rc = b.receipt();
        std::string why;
        CHECK(verify_bridge_receipt(rc, &why) && why == "OK");
        CHECK(std::string(rc.control) == control_mode_name(cm));
        CHECK(rc.config_sha256 == config_sha);
        CHECK(rc.gates_enforced == (cm != ControlMode::Unmanaged));
        if (cm == ControlMode::Guarded) {
            guarded_codecs = joined;
            guarded_receipts = rc.sha256;
        } else if (cm == ControlMode::ConfigOnly) {
            config_only_codecs = joined;
            CHECK(joined ==
                  b.resolved().primary_runtime_codec + "," +
                          b.resolved().primary_runtime_codec + "," +
                          b.resolved().primary_runtime_codec + "," +
                          b.resolved().primary_runtime_codec);
            CHECK(rc.sha256 != guarded_receipts);
        } else if (cm == ControlMode::Static) {
            static_codecs = joined;
            CHECK(rc.sha256 != guarded_receipts);
            CHECK(rc.sha256 != b.receipt().sha256 ||
                  rc.canonical_json == b.receipt().canonical_json);
        } else {
            CHECK(joined == guarded_codecs);
            CHECK(rc.sha256 != guarded_receipts);
        }
        SyntheticValidationReport rep = run_synthetic_validation(req, scfg, cm);
        expect_ok(std::string("matched-run-") + control_mode_name(cm),
                  rep.status);
        CHECK(rep.receipt_verified && rep.plan_verified);
        CHECK(rep.cache_state_digest_present);
    }
    CHECK(!guarded_codecs.empty());
    CHECK(!config_only_codecs.empty());
    CHECK(!static_codecs.empty());

    // Matched quiet-hours control: Guarded fails closed, Unmanaged accepts the
    // same request/config/profile and records gates_enforced=false.
    const std::string quiet_json = make_profile_doc(
            "{\"scheduler.quiet_start_hour\":21,"
            "\"scheduler.quiet_end_hour\":9}");
    cyber_llama::runtime_profiles::Document quiet_doc;
    CHECK(parse_doc(quiet_json, quiet_doc));
    BridgeRequest qreq;
    qreq.use_runtime_profile = true;
    qreq.runtime_document = quiet_doc;
    qreq.local_hour = 23;
    CreateResult gq = ServerKvRuntimeBridge::create(qreq, BridgeConfig{},
                                                    ControlMode::Guarded);
    expect_kind("matched-quiet-guarded", gq.status, Kind::NoData,
                "local-model-forbidden-quiet-hours");
    CHECK(gq.bridge == nullptr);
    CreateResult uq = ServerKvRuntimeBridge::create(qreq, BridgeConfig{},
                                                    ControlMode::Unmanaged);
    expect_ok("matched-quiet-unmanaged", uq.status);
    CHECK(uq.bridge != nullptr);
    if (uq.bridge) {
        CHECK(!uq.bridge->resolved().gates_enforced);
        CHECK(uq.bridge->resolved().gate_bypassed);
        CHECK(uq.bridge->resolved().quiet_token ==
              "NODATA:local-model-forbidden-quiet-hours");
        const std::vector<float> k = make_block(32, 8, 31);
        const std::vector<float> v = make_block(32, 8, 37, 1.0f);
        expect_ok("quiet-unmanaged-store",
                  uq.bridge->store_page(0, 0, 0, k, v).status);
        BridgeGetResult g = uq.bridge->get_page(0, 0, 0);
        expect_ok("quiet-unmanaged-get", g.status);
        CHECK(g.runtime.keys == k && g.runtime.values == v);
        const BridgeReceipt rc = uq.bridge->receipt();
        CHECK(!rc.gates_enforced);
        CHECK(rc.control == "unmanaged");
        std::string why;
        CHECK(verify_bridge_receipt(rc, &why) && why == "OK");
    }
}

} // namespace

int main() {
    test_metadata_status_controls();
    test_bridge_config_validation();
    test_default_lossless_and_no_compression_controls();
    test_codec_mapping_matrix();
    test_policy_roundtrip_long_horizon();
    test_runtime_profile_quiet_and_mapping();
    test_plan_and_synthetic_validation();
    test_cache_ops_roundtrip_prefetch_pin();
    test_rejections_unsupported_unsafe_secret_overbudget();
    test_rights_latency_and_tamper();
    test_determinism_and_receipt_tamper();
    test_matched_controls();

    std::printf("test_server_kv_runtime_bridge: %d passed, %d failed\n",
                g_tr.passed, g_tr.failed);
    return g_tr.failed == 0 ? 0 : 1;
}
