// R292 tests for the deterministic end-to-end attention-aware compressed KV
// cache runtime.
//
// Synthetic fixtures are labelled SYNTHETIC. The optional captured-KV check is
// labelled OBSERVED-CAPTURED only when the bounded read-only KVEX0001 parse
// succeeds; its queries remain SYNTHETIC seeded. Classical CPU only; no quantum
// or model-quality claim.

#include "cyber_llama/kv_attention_runtime.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iterator>
#include <limits>
#include <set>
#include <string>
#include <vector>

using namespace cyber_llama::kvrt;
using cyber_llama::kvae::AttentionInput;
namespace kvap = cyber_llama::kvap;
namespace kvae = cyber_llama::kvae;
namespace kvguard = cyber_llama::kvguard;

static int g_failures = 0;
static int g_checks = 0;

#define CHECK_TRUE(cond)                                                     \
    do {                                                                     \
        ++g_checks;                                                          \
        if (!(cond)) {                                                       \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__,     \
                         #cond);                                             \
            ++g_failures;                                                    \
        }                                                                    \
    } while (0)

#define CHECK_NEAR(a, b, eps)                                                \
    do {                                                                     \
        ++g_checks;                                                          \
        const double va = (a);                                               \
        const double vb = (b);                                               \
        const double ve = (eps);                                             \
        if (!(std::fabs(va - vb) <= ve)) {                                    \
            std::fprintf(stderr,                                            \
                         "FAIL %s:%d: |%.17g - %.17g| > %.17g\n", __FILE__,  \
                         __LINE__, va, vb, ve);                              \
            ++g_failures;                                                    \
        }                                                                    \
    } while (0)

#define CHECK_PREFIX(value, prefix)                                          \
    CHECK_TRUE(std::string(value).rfind(prefix, 0) == 0)

namespace {

constexpr double kTol = 1.0e-14;

// -----------------------------------------------------------------------------
// Fixture builders (SYNTHETIC)
// -----------------------------------------------------------------------------

AttentionInput make_structured_input(uint32_t T = 64, uint32_t D = 8,
                                     uint32_t Q = 8, uint32_t H = 4) {
    AttentionInput combined;
    combined.shape.layers = 1;
    combined.shape.heads = H;
    combined.shape.tokens = T;
    combined.shape.dim = D;
    combined.queries = Q;
    combined.query_seed = 0x5232393253514E31ULL; // "R292SQN1"
    combined.causal = true;
    combined.data_provenance = "SYNTHETIC:r292-structured-long";
    combined.query_provenance = "SYNTHETIC:r292-seeded";
    for (uint32_t h = 0; h < H; ++h) {
        kvae::SyntheticAttentionSpec spec;
        spec.layers = 1;
        spec.heads = 1;
        spec.tokens = T;
        spec.queries = Q;
        spec.dim = D;
        spec.seed = 0x5232393253465831ULL + h; // "R292SFX1" + h
        if (h < H / 2) {
            spec.pattern = kvae::AttentionPattern::Needle;
            spec.needles = 3;
            spec.needle_scale = 30.0;
        } else {
            spec.pattern = kvae::AttentionPattern::LowRank;
            spec.low_rank = 2;
            spec.noise = 0.001;
        }
        const AttentionInput one = kvae::make_synthetic_attention_input(spec);
        combined.keys.insert(combined.keys.end(), one.keys.begin(), one.keys.end());
        combined.values.insert(combined.values.end(), one.values.begin(),
                               one.values.end());
    }
    (void)kvae::resolve_attention_queries(combined);
    return combined;
}

AttentionInput make_isotropic_input(uint32_t T = 64, uint32_t D = 8,
                                    uint32_t Q = 8, uint32_t H = 4) {
    kvae::SyntheticAttentionSpec spec;
    spec.layers = 1;
    spec.heads = 1;
    spec.tokens = T;
    spec.queries = Q;
    spec.dim = D;
    spec.seed = 0x52323932534F4631ULL; // "R292SOF1"
    spec.pattern = kvae::AttentionPattern::Clustered;
    AttentionInput base = kvae::make_synthetic_attention_input(spec);
    base.queries = Q;
    (void)kvae::resolve_attention_queries(base);

    AttentionInput combined;
    combined.shape = base.shape;
    combined.shape.heads = H;
    combined.queries = base.queries;
    combined.query_seed = base.query_seed;
    combined.query_positions = base.query_positions;
    combined.causal = true;
    combined.data_provenance = "SYNTHETIC:r292-isotropic";
    combined.query_provenance = "SYNTHETIC:r292-seeded";
    for (uint32_t h = 0; h < H; ++h) {
        combined.keys.insert(combined.keys.end(), base.keys.begin(), base.keys.end());
        combined.values.insert(combined.values.end(), base.values.begin(),
                               base.values.end());
        combined.query.insert(combined.query.end(), base.query.begin(),
                              base.query.end());
    }
    return combined;
}

RuntimeConfig structured_config() {
    RuntimeConfig cfg;
    cfg.tokens_per_page = 32;
    cfg.top_k = 4;
    cfg.hot_capacity_pages = 4;
    cfg.max_hot_bytes = 8ull << 20;
    cfg.max_pages = 4096;
    cfg.max_cold_bytes = 64ull << 20;
    cfg.max_page_elements = 1u << 20;
    cfg.max_envelope_bytes = 8ull << 20;
    cfg.lookahead_pages = 1;
    cfg.constraints.global_byte_ratio = 1.5;
    cfg.policy.top_k = 4;
    cfg.policy.weights.softmax_kl = 1.0;
    cfg.policy.weights.output_error = 0.0;
    cfg.policy.weights.logits_error = 0.0;
    cfg.policy.weights.topk_deficit = 0.0;
    cfg.attention_critical = {kvap::KvPolicyUnitId{0, 0}};
    return cfg;
}

RuntimeConfig cache_config() {
    RuntimeConfig cfg;
    cfg.tokens_per_page = 32;
    cfg.top_k = 4;
    cfg.hot_capacity_pages = 3;
    cfg.max_hot_bytes = 1ull << 20;
    cfg.max_pages = 64;
    cfg.max_cold_bytes = 1ull << 20;
    cfg.max_page_elements = 1u << 20;
    cfg.max_envelope_bytes = 1ull << 20;
    cfg.lookahead_pages = 1;
    cfg.deletion_free = true;
    return cfg;
}

AccessContext access_for(const std::string & tenant, const std::string & session,
                         uint64_t rights = kvguard::kRightRead |
                                           kvguard::kRightDecode) {
    AccessContext a;
    a.owner.tenant = tenant;
    a.owner.session = session;
    a.rights = rights;
    return a;
}

std::vector<float> make_block(uint32_t tokens, uint32_t dim, uint64_t seed,
                              float shift = 0.0f) {
    std::vector<float> out(size_t(tokens) * dim);
    for (uint32_t t = 0; t < tokens; ++t) {
        for (uint32_t d = 0; d < dim; ++d) {
            const size_t i = size_t(t) * dim + d;
            const double x = double(t + 1) * 0.17 + double(d + 1) * 0.31 +
                             double(seed % 17) * 0.05;
            out[i] = float(std::sin(x) + shift * 0.05 * std::cos(x * 0.7));
        }
    }
    return out;
}

// Deterministic xorshift fixture (SYNTHETIC); no library RNG state.
std::vector<float> make_pseudo_random(uint32_t tokens, uint32_t dim,
                                      uint64_t seed) {
    std::vector<float> out(size_t(tokens) * dim);
    uint64_t s = seed != 0 ? seed : 0x9E3779B97F4A7C15ULL;
    for (float & x : out) {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        x = float(double(s >> 11) * (1.0 / 9007199254740992.0) - 1.0);
    }
    return out;
}

double relative_frobenius(const std::vector<float> & ref,
                          const std::vector<float> & got) {
    if (ref.size() != got.size() || ref.empty()) {
        return std::numeric_limits<double>::infinity();
    }
    double err = 0.0;
    double norm = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const double d = double(got[i]) - double(ref[i]);
        err += d * d;
        norm += double(ref[i]) * double(ref[i]);
    }
    return norm == 0.0 ? std::sqrt(err) : std::sqrt(err / norm);
}

uint16_t wire_version_of(const std::vector<uint8_t> & wire) {
    if (wire.size() < 6) return 0;
    return uint16_t(wire[4]) | uint16_t(uint16_t(wire[5]) << 8);
}

// Documented R385 runtime catalog relative-error contract for v2 lanes.
double v2_error_budget(uint8_t bits) {
    switch (bits) {
        case 4: return 0.05;
        case 8: return 0.006;
        case 10: return 0.0025;
        case 12: return 0.001;
        case 16: return 0.0005;
        default: return 0.05;
    }
}

bool all_finite(const std::vector<float> & v) {
    for (float x : v) {
        if (!std::isfinite(x)) return false;
    }
    return true;
}

bool same_floats(const std::vector<float> & a, const std::vector<float> & b) {
    if (a.size() != b.size()) return false;
    if (a.empty()) return true;
    return std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}

const StrategyMetrics * strategy_by_id(const SimulationReport & report,
                                       const std::string & id) {
    for (const StrategyMetrics & s : report.strategies) {
        if (s.id == id) return &s;
    }
    return nullptr;
}

const ControlComparison * comparison_by_id(const SimulationReport & report,
                                           const std::string & id) {
    for (const ControlComparison & c : report.comparisons) {
        if (c.control_id == id) return &c;
    }
    return nullptr;
}

std::string file_sha256(const std::string & path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return std::string();
    const std::string bytes((std::istreambuf_iterator<char>(f)),
                            std::istreambuf_iterator<char>());
    return kvae::sha256_hex(bytes);
}

// -----------------------------------------------------------------------------
// Metadata / status / catalog
// -----------------------------------------------------------------------------

void test_metadata_status_catalog() {
    CHECK_TRUE(std::string(execution_class()) == "classical-cpu-deterministic");
    CHECK_PREFIX(std::string(module_version()), "R292");
    CHECK_TRUE(std::string(scope_note()).find("no-quantum") != std::string::npos);
    CHECK_TRUE(make_ok().token() == "OBSERVED");
    CHECK_TRUE(make_nodata("x").token() == "NODATA:x");
    CHECK_TRUE(make_rejected("y").token() == "RED:y");
    CHECK_TRUE(make_nodata("").token() == "NODATA:unspecified");
    CHECK_TRUE(std::string(status_code_name(StatusCode::NoData)) == "NODATA");
    CHECK_TRUE(std::string(status_code_name(StatusCode::Rejected)) == "RED");

    const auto & catalog = codec_catalog();
    std::set<std::string> families;
    for (const CodecSpec & s : catalog) families.insert(s.family);
    CHECK_TRUE(families.count("control") != 0);
    CHECK_TRUE(families.count("kvql") != 0);
    CHECK_TRUE(families.count("kvre") != 0);
    CHECK_TRUE(families.count("kvmp") != 0);
    CHECK_TRUE(families.count("astr") != 0);
    CHECK_TRUE(families.count("shard") != 0);
    CHECK_TRUE(find_codec("identity_fp32") != nullptr);
    CHECK_TRUE(find_codec("identity_fp32")->lossless);
    CHECK_TRUE(find_codec("kvql_rot8") != nullptr);
    CHECK_TRUE(find_codec("kvre_fixed4") != nullptr);
    CHECK_TRUE(find_codec("kvmp_b8") != nullptr);
    CHECK_TRUE(find_codec("astr_r8") != nullptr);
    CHECK_TRUE(find_codec("shard_r4") != nullptr);
    CHECK_TRUE(find_codec("no-such-codec") == nullptr);
    const std::vector<std::string> ids = default_codec_ids();
    CHECK_TRUE(ids.size() == catalog.size());
    CHECK_TRUE(std::find(ids.begin(), ids.end(), "identity_fp32") != ids.end());
    CHECK_TRUE(std::find(ids.begin(), ids.end(), "kvmp_b4") != ids.end());

    RuntimeConfig cfg;
    std::string why;
    CHECK_TRUE(validate_config(cfg, &why) == StatusCode::Ok);
    RuntimeConfig bad = cfg;
    bad.tokens_per_page = 0;
    CHECK_TRUE(validate_config(bad, &why) == StatusCode::Rejected);
    CHECK_TRUE(why == "page-shape");
    bad = cfg;
    bad.deletion_free = false;
    CHECK_TRUE(validate_config(bad, &why) == StatusCode::Rejected);
    CHECK_TRUE(why == "deletion-free-required");
    bad = cfg;
    bad.codec_ids = {"no-such-codec"};
    CHECK_TRUE(validate_config(bad, &why) == StatusCode::Rejected);
    CHECK_TRUE(why == "unknown-codec");
    bad = cfg;
    bad.codec_ids = {"kvql_rot8", "kvql_rot8"};
    CHECK_TRUE(validate_config(bad, &why) == StatusCode::Rejected);
    CHECK_TRUE(why == "duplicate-codec");
    CHECK_TRUE(config_canonical(cfg).find("kvrt/v1") == 0);
}

// -----------------------------------------------------------------------------
// Codec matrix round-trip / malformed wire
// -----------------------------------------------------------------------------

void test_codec_matrix_roundtrip() {
    const uint32_t T = 32;
    const uint32_t D = 8;
    const std::vector<float> mat = make_block(T, D, 7);
    for (const std::string & id : default_codec_ids()) {
        std::vector<uint8_t> wire;
        double rel = -1.0;
        bool lossless = false;
        const StatusCode st = encode_matrix(id, mat.data(), T, D, wire, &rel,
                                            &lossless);
        CHECK_TRUE(st == StatusCode::Ok);
        CHECK_TRUE(!wire.empty());
        CHECK_TRUE(std::isfinite(rel) && rel >= 0.0);
        std::vector<float> dec;
        CHECK_TRUE(decode_matrix(id, wire.data(), wire.size(), T, D, dec) ==
                   StatusCode::Ok);
        CHECK_TRUE(dec.size() == mat.size());
        CHECK_TRUE(all_finite(dec));
        const double measured = [&]() {
            double err = 0.0, norm = 0.0;
            for (size_t i = 0; i < mat.size(); ++i) {
                const double d = double(dec[i]) - double(mat[i]);
                err += d * d;
                norm += double(mat[i]) * double(mat[i]);
            }
            return std::sqrt(err / norm);
        }();
        CHECK_NEAR(measured, rel, 1e-12);
        if (id == "identity_fp32") {
            CHECK_TRUE(lossless);
            CHECK_TRUE(wire.size() == size_t(T) * D * sizeof(float));
            CHECK_NEAR(rel, 0.0, 0.0);
            CHECK_TRUE(same_floats(mat, dec));
        } else {
            CHECK_TRUE(!lossless);
        }
        // Flip a payload byte: every sealed codec wire must fail closed;
        // identity_fp32 is raw framing whose integrity is the KVG1 envelope.
        if (id != "identity_fp32") {
            std::vector<uint8_t> tampered = wire;
            tampered[tampered.size() / 2] ^= 0xffu;
            std::vector<float> tmp;
            CHECK_TRUE(decode_matrix(id, tampered.data(), tampered.size(), T, D,
                                     tmp) != StatusCode::Ok);
        }
    }
    // Malformed encode/decode inputs.
    std::vector<uint8_t> wire;
    std::vector<float> bad = mat;
    bad[3] = std::numeric_limits<float>::quiet_NaN();
    CHECK_TRUE(encode_matrix("kvql_rot8", bad.data(), T, D, wire) ==
               StatusCode::Rejected);
    CHECK_TRUE(encode_matrix("no-such-codec", mat.data(), T, D, wire) ==
               StatusCode::Rejected);
    CHECK_TRUE(encode_matrix("identity_fp32", nullptr, T, D, wire) ==
               StatusCode::Rejected);
    std::vector<float> out;
    const uint8_t junk[4] = {1, 2, 3, 4};
    CHECK_TRUE(decode_matrix("kvql_rot8", junk, sizeof(junk), T, D, out) !=
               StatusCode::Ok);
    CHECK_TRUE(decode_matrix("identity_fp32", junk, sizeof(junk), T, D, out) !=
               StatusCode::Ok);
}

// -----------------------------------------------------------------------------
// Cache guards, ownership, pinning/critical, prefetch, tamper
// -----------------------------------------------------------------------------

void test_cache_guards_ownership_protection() {
    // Create guards.
    RuntimeConfig bad = cache_config();
    bad.tokens_per_page = 0;
    auto cr = AttentionKvRuntime::create(bad, 1, 1, 32, 8);
    CHECK_TRUE(!cr.status.ok());
    CHECK_PREFIX(cr.status.token(), "RED:");

    bad = cache_config();
    cr = AttentionKvRuntime::create(bad, 1, 1, 30, 8);
    CHECK_TRUE(cr.status.code == StatusCode::Rejected);
    CHECK_TRUE(cr.status.reason == "page-shape");

    bad = cache_config();
    bad.max_hot_bytes = 16;
    cr = AttentionKvRuntime::create(bad, 1, 1, 32, 8);
    CHECK_TRUE(cr.status.code == StatusCode::Rejected);
    CHECK_TRUE(cr.status.reason == "hot-bytes-too-small");

    cr = AttentionKvRuntime::create(cache_config(), 0, 1, 32, 8);
    CHECK_TRUE(cr.status.code == StatusCode::NoData);

    cr = AttentionKvRuntime::create(cache_config(), 1, 2, 64, 8);
    CHECK_TRUE(cr.status.ok());
    CHECK_TRUE(cr.runtime != nullptr);
    if (!cr.runtime) return;
    AttentionKvRuntime & rt = *cr.runtime;
    CHECK_TRUE(rt.layers() == 1 && rt.heads() == 2);
    CHECK_TRUE(rt.tokens() == 64 && rt.dim() == 8);
    CHECK_TRUE(rt.tokens_per_page() == 32 && rt.pages_per_unit() == 2);
    CHECK_TRUE(!rt.closed());

    const AccessContext a1 = access_for("tenantA", "s1");
    const AccessContext a2 = access_for("tenantA", "s2");
    const AccessContext b1 = access_for("tenantB", "s1");
    const PageKey key{0, 0, 0};
    const std::vector<float> k = make_block(32, 8, 1);
    const std::vector<float> v = make_block(32, 8, 2, 1.0f);

    // Access / argument guards.
    CHECK_TRUE(rt.store_page(access_for("bad/tenant", "s1"), key, k, v,
                             "kvql_rot8").status.code == StatusCode::Rejected);
    CHECK_TRUE(rt.store_page(access_for("tenantA", "s1", kvguard::kRightRead),
                             key, k, v, "kvql_rot8").status.code ==
               StatusCode::Rejected);
    CHECK_TRUE(rt.store_page(access_for("tenantA", "s1",
                                        kvguard::kRightRead |
                                            kvguard::kRightDecode |
                                            (1ull << 9)),
                             key, k, v, "kvql_rot8").status.code ==
               StatusCode::Rejected);
    CHECK_TRUE(rt.store_page(a1, PageKey{1, 0, 0}, k, v, "kvql_rot8").status.code ==
               StatusCode::Rejected);
    CHECK_TRUE(rt.store_page(a1, PageKey{0, 0, 2}, k, v, "kvql_rot8").status.code ==
               StatusCode::Rejected);
    CHECK_TRUE(rt.store_page(a1, key, k, v, "no-such-codec").status.code ==
               StatusCode::Rejected);
    std::vector<float> nonfinite = k;
    nonfinite[0] = std::numeric_limits<float>::quiet_NaN();
    CHECK_TRUE(rt.store_page(a1, key, nonfinite, v, "kvql_rot8").status.code ==
               StatusCode::Rejected);
    std::vector<float> shortv = v;
    shortv.pop_back();
    CHECK_TRUE(rt.store_page(a1, key, k, shortv, "kvql_rot8").status.code ==
               StatusCode::NoData);

    // Store + duplicate/replace.
    StoreResult sr = rt.store_page(a1, key, k, v, "kvql_rot8");
    CHECK_TRUE(sr.status.ok());
    CHECK_TRUE(!sr.replaced);
    CHECK_TRUE(sr.envelope_bytes > sr.codec_wire_bytes);
    CHECK_TRUE(sr.codec_wire_bytes > 0);
    CHECK_TRUE(sr.raw_bytes == 32ull * 8 * 2 * 4);
    CHECK_TRUE(sr.envelope_sha256.size() == 64);
    CHECK_TRUE(rt.store_page(a1, key, k, v, "kvql_rot8").status.reason ==
               "duplicate-page");
    GetResult g = rt.get_page(a1, key);
    CHECK_TRUE(g.status.ok());
    CHECK_TRUE(g.decompressed);
    CHECK_TRUE(g.miss);
    CHECK_TRUE(!g.hit);
    CHECK_TRUE(rt.store_page(a1, key, k, v, "kvql_rot8").status.code ==
               StatusCode::Rejected);
    CHECK_TRUE(rt.metrics().duplicate_rejections >= 2);
    const std::vector<float> k2 = make_block(32, 8, 5, 2.0f);
    StoreResult rep = rt.store_page(a1, key, k2, v, "kvql_rot8", false, false,
                                    true);
    CHECK_TRUE(rep.status.ok());
    CHECK_TRUE(rep.replaced);
    GetResult g2 = rt.get_page(a1, key);
    CHECK_TRUE(g2.status.ok());
    CHECK_TRUE(g2.keys.size() == k2.size());
    CHECK_TRUE(rt.metrics().replacements == 1);

    // Session/tenant isolation with identical page key.
    const std::vector<float> k_s2 = make_block(32, 8, 11);
    const std::vector<float> k_b1 = make_block(32, 8, 23);
    CHECK_TRUE(rt.store_page(a2, key, k_s2, v, "kvql_rot4").status.ok());
    CHECK_TRUE(rt.store_page(b1, key, k_b1, v, "kvre_fixed4").status.ok());
    CHECK_TRUE(rt.get_page(a1, key).keys.size() == k2.size());
    CHECK_TRUE(rt.get_page(a2, key).status.ok());
    CHECK_TRUE(rt.get_page(b1, key).status.ok());
    CHECK_TRUE(rt.metrics().hits >= 1); // a1 hot copy survived isolation stores
    CHECK_TRUE(rt.metrics().misses >= 2);
    // Unrelated key is absent, not zeroed.
    GetResult missing = rt.get_page(a1, PageKey{0, 1, 1});
    CHECK_TRUE(missing.status.code == StatusCode::NoData);
    CHECK_TRUE(missing.status.token().rfind("NODATA:not-found", 0) == 0);
    CHECK_TRUE(missing.keys.empty());
    // Tenant metrics separate.
    auto tm = rt.tenant_metrics();
    CHECK_TRUE(tm.count("tenantA") == 1);
    CHECK_TRUE(tm.count("tenantB") == 1);
    CHECK_TRUE(tm["tenantB"].pages == 1);
    const std::string state_before = rt.canonical_state();
    const std::string digest_before = rt.state_digest();
    CHECK_TRUE(state_before.find("\"deletion_free\":true") != std::string::npos);
    CHECK_TRUE(digest_before.size() == 64);

    // Clear hot only; cold records survive (no deletion API).
    CHECK_TRUE(rt.clear_hot().ok());
    GetResult after_clear = rt.get_page(a1, key);
    CHECK_TRUE(after_clear.status.ok());
    CHECK_TRUE(after_clear.keys.size() == k2.size());
    CHECK_TRUE(rt.canonical_state().find("\"pages_live\":3") != std::string::npos);
    const Receipt rc = rt.receipt();
    CHECK_TRUE(rc.sha256.size() == 64);
    CHECK_TRUE(sha256_hex(rc.canonical) == rc.sha256);

    // Pinning / attention-critical protection.
    RuntimeConfig pc = cache_config();
    pc.tokens_per_page = 32;
    pc.hot_capacity_pages = 3;
    auto cpr = AttentionKvRuntime::create(pc, 1, 2, 64, 8);
    CHECK_TRUE(cpr.status.ok());
    if (cpr.runtime) {
        AttentionKvRuntime & pr = *cpr.runtime;
        const AccessContext ac = access_for("protect", "s1");
        const std::vector<float> pk = make_block(32, 8, 1);
        const std::vector<float> pv = make_block(32, 8, 2);
        // H0 page0 pinned; H0 page1 attention-critical; both warm into hot.
        StoreResult s0 = pr.store_page(ac, PageKey{0, 0, 0}, pk, pv, "kvql_rot8",
                                       true, false);
        StoreResult s1 = pr.store_page(ac, PageKey{0, 0, 1}, pk, pv, "kvql_rot4",
                                       false, true);
        CHECK_TRUE(s0.status.ok() && s1.status.ok());
        CHECK_TRUE(pr.metrics().attention_critical_protections >= 1);
        CHECK_TRUE(pr.metrics().decompress_calls == 0);
        PageInfo pi;
        CHECK_TRUE(pr.page_info(ac, PageKey{0, 0, 0}, pi).ok());
        CHECK_TRUE(pi.hot && pi.pinned && !pi.attention_critical);
        CHECK_TRUE(pi.pin_count >= 1);
        CHECK_TRUE(pr.page_info(ac, PageKey{0, 0, 1}, pi).ok());
        CHECK_TRUE(pi.hot && pi.attention_critical);
        // Store remaining pages cold-only, then fault them through hot tier.
        CHECK_TRUE(pr.store_page(ac, PageKey{0, 1, 0}, pk, pv, "kvql_rot8").status.ok());
        CHECK_TRUE(pr.store_page(ac, PageKey{0, 1, 1}, pk, pv, "kvql_rot4").status.ok());
        CHECK_TRUE(pr.get_page(ac, PageKey{0, 1, 0}).status.ok());
        CHECK_TRUE(pr.get_page(ac, PageKey{0, 1, 1}).status.ok());
        CHECK_TRUE(pr.metrics().evictions >= 1);
        CHECK_TRUE(pr.metrics().pinned_protections >= 1);
        // Unpinned page evicted, protected pages remain hot.
        CHECK_TRUE(pr.page_info(ac, PageKey{0, 0, 0}, pi).ok() && pi.hot);
        CHECK_TRUE(pr.page_info(ac, PageKey{0, 0, 1}, pi).ok() && pi.hot);
        CHECK_TRUE(pr.clear_hot().ok());
        CHECK_TRUE(pr.page_info(ac, PageKey{0, 0, 0}, pi).ok() && pi.hot);
        CHECK_TRUE(pr.page_info(ac, PageKey{0, 0, 1}, pi).ok() && pi.hot);
        CHECK_TRUE(pr.page_info(ac, PageKey{0, 1, 1}, pi).ok() && !pi.hot);
        CHECK_TRUE(pr.get_page(ac, PageKey{0, 0, 0}).hit);
        CHECK_TRUE(pr.unpin_page(ac, PageKey{0, 0, 0}).ok());
        CHECK_TRUE(pr.unpin_page(ac, PageKey{0, 0, 0}).code ==
                   StatusCode::Rejected);
        CHECK_TRUE(pr.set_attention_critical(ac, PageKey{0, 0, 1}, false).ok());
        CHECK_TRUE(pr.clear_hot().ok());
        CHECK_TRUE(pr.page_info(ac, PageKey{0, 0, 0}, pi).ok() && !pi.hot);
        CHECK_TRUE(pr.page_info(ac, PageKey{0, 0, 1}, pi).ok() && !pi.hot);
    }

    // Prefetch / lookahead.
    RuntimeConfig pf = cache_config();
    pf.hot_capacity_pages = 1;
    pf.tokens_per_page = 32;
    auto crp = AttentionKvRuntime::create(pf, 1, 1, 64, 8);
    CHECK_TRUE(crp.status.ok());
    if (crp.runtime) {
        AttentionKvRuntime & pr = *crp.runtime;
        const AccessContext ac = access_for("pf", "s1");
        const std::vector<float> pk = make_block(32, 8, 3);
        const std::vector<float> pv = make_block(32, 8, 4);
        CHECK_TRUE(pr.store_page(ac, PageKey{0, 0, 0}, pk, pv, "kvql_rot8").status.ok());
        CHECK_TRUE(pr.store_page(ac, PageKey{0, 0, 1}, pk, pv, "kvql_rot4").status.ok());
        CHECK_TRUE(pr.prefetch_page(ac, PageKey{0, 0, 1}).ok());
        CHECK_TRUE(pr.metrics().prefetch_requests == 1);
        CHECK_TRUE(pr.metrics().prefetch_fills == 1);
        CHECK_TRUE(pr.prefetch_page(ac, PageKey{0, 0, 1}).ok()); // already hot
        CHECK_TRUE(pr.metrics().prefetch_fills == 1);
        GetResult hg = pr.get_page(ac, PageKey{0, 0, 1});
        CHECK_TRUE(hg.status.ok() && hg.hit && hg.prefetched);
        CHECK_TRUE(pr.metrics().prefetch_used == 1);
        CHECK_TRUE(pr.prefetch_page(ac, PageKey{0, 0, 1}).ok());
        CHECK_TRUE(pr.get_page(ac, PageKey{0, 0, 0}).status.ok());
        uint32_t looked = 0;
        CHECK_TRUE(pr.prefetch_lookahead(ac, PageKey{0, 0, 0}, 1, &looked).ok());
        CHECK_TRUE(looked == 1);
        CHECK_TRUE(pr.prefetch_page(ac, PageKey{0, 0, 2}).code ==
                   StatusCode::Rejected);
    }

    // Overbudget cold storage fails closed.
    RuntimeConfig small = cache_config();
    small.max_cold_bytes = 1500;
    auto csmall = AttentionKvRuntime::create(small, 1, 1, 64, 8);
    CHECK_TRUE(csmall.status.ok());
    if (csmall.runtime) {
        AttentionKvRuntime & sr = *csmall.runtime;
        const AccessContext ac = access_for("budget", "s1");
        const std::vector<float> pk = make_block(32, 8, 5);
        const std::vector<float> pv = make_block(32, 8, 6);
        CHECK_TRUE(sr.store_page(ac, PageKey{0, 0, 0}, pk, pv, "kvql_rot8").status.ok());
        StoreResult over = sr.store_page(ac, PageKey{0, 0, 1}, pk, pv, "kvql_rot8");
        CHECK_TRUE(over.status.code == StatusCode::Rejected);
        CHECK_PREFIX(over.status.token(), "RED:cold-tier-full");
        CHECK_TRUE(sr.metrics().store_rejections >= 1);
    }
    RuntimeConfig tiny = cache_config();
    tiny.max_pages = 1;
    auto ctiny = AttentionKvRuntime::create(tiny, 1, 1, 64, 8);
    CHECK_TRUE(ctiny.status.ok());
    if (ctiny.runtime) {
        AttentionKvRuntime & tr = *ctiny.runtime;
        const AccessContext ac = access_for("pages", "s1");
        const std::vector<float> pk = make_block(32, 8, 5);
        const std::vector<float> pv = make_block(32, 8, 6);
        CHECK_TRUE(tr.store_page(ac, PageKey{0, 0, 0}, pk, pv, "kvql_rot8").status.ok());
        StoreResult over = tr.store_page(ac, PageKey{0, 0, 1}, pk, pv, "kvql_rot8");
        CHECK_TRUE(over.status.code == StatusCode::Rejected);
        CHECK_PREFIX(over.status.token(), "RED:bounds-exceeded");
    }

    // Tamper detection (record metadata stale / coherent malformed / wrong owner).
    auto ct = AttentionKvRuntime::create(cache_config(), 1, 1, 32, 8);
    CHECK_TRUE(ct.status.ok());
    if (ct.runtime) {
        AttentionKvRuntime & tr = *ct.runtime;
        const AccessContext ac = access_for("tamper", "s1");
        const PageKey tk{0, 0, 0};
        const std::vector<float> pk = make_block(32, 8, 9);
        const std::vector<float> pv = make_block(32, 8, 10);
        CHECK_TRUE(tr.store_page(ac, tk, pk, pv, "kvre_fixed8").status.ok());
        const std::vector<uint8_t> * env = tr.debug_envelope(ac, tk);
        CHECK_TRUE(env != nullptr && env->size() > 200);
        if (env != nullptr) {
            std::vector<uint8_t> bit_tamper = *env;
            bit_tamper[bit_tamper.size() / 2] ^= 0x5au;
            CHECK_TRUE(tr.debug_replace_envelope(ac, tk, bit_tamper, false));
            GetResult tg = tr.get_page(ac, tk);
            CHECK_TRUE(tg.status.code == StatusCode::Rejected);
            CHECK_PREFIX(tg.status.token(), "RED:");
            CHECK_TRUE(tr.metrics().tamper_detections >= 1);
        }
        // Coherent-but-malformed envelope (metadata updated from new bytes).
        std::vector<uint8_t> malformed = {'K', 'V', 'G', '1', 0, 1, 2, 3};
        CHECK_TRUE(tr.debug_replace_envelope(ac, tk, malformed, true));
        (void)tr.clear_hot();
        GetResult mg = tr.get_page(ac, tk);
        CHECK_TRUE(mg.status.code == StatusCode::Rejected);
        CHECK_PREFIX(mg.status.token(), "RED:");
        // Wrong-owner envelope swapped into this record.
        auto c2 = AttentionKvRuntime::create(cache_config(), 1, 1, 32, 8);
        CHECK_TRUE(c2.status.ok());
        if (c2.runtime) {
            AttentionKvRuntime & r2 = *c2.runtime;
            const AccessContext s1 = access_for("ownerA", "s1");
            const AccessContext s2 = access_for("ownerA", "s2");
            const PageKey k2 = PageKey{0, 0, 0};
            CHECK_TRUE(r2.store_page(s1, k2, pk, pv, "kvql_rot8").status.ok());
            CHECK_TRUE(r2.store_page(s2, k2, pk, pv, "kvql_rot8").status.ok());
            const std::vector<uint8_t> * e1 = r2.debug_envelope(s1, k2);
            CHECK_TRUE(e1 != nullptr);
            if (e1 != nullptr) {
                CHECK_TRUE(r2.debug_replace_envelope(s2, k2, *e1, true));
                GetResult og = r2.get_page(s2, k2);
                CHECK_TRUE(og.status.code == StatusCode::Rejected);
                CHECK_PREFIX(og.status.token(), "RED:");
            }
        }
    }

    // Determinism of fresh runtimes + state/receipt.
    auto run_once = [](std::string & state, std::string & receipt_sha,
                       uint64_t & hits, uint64_t & misses) {
        auto c = AttentionKvRuntime::create(cache_config(), 1, 1, 64, 8);
        if (!c.runtime) return false;
        AttentionKvRuntime & r = *c.runtime;
        const AccessContext ac = access_for("det", "s1");
        const PageKey k0{0, 0, 0};
        const PageKey k1{0, 0, 1};
        const std::vector<float> pk = make_block(32, 8, 1);
        const std::vector<float> pv = make_block(32, 8, 2);
        if (!r.store_page(ac, k0, pk, pv, "kvql_rot8").status.ok()) return false;
        if (!r.store_page(ac, k1, pk, pv, "kvre_fixed4").status.ok()) return false;
        if (!r.get_page(ac, k0).status.ok()) return false;
        if (!r.prefetch_page(ac, k1).ok()) return false;
        if (!r.get_page(ac, k1).status.ok()) return false;
        if (!r.get_page(ac, k0).status.ok()) return false;
        state = r.canonical_state();
        receipt_sha = r.receipt().sha256;
        hits = r.metrics().hits;
        misses = r.metrics().misses;
        return true;
    };
    std::string st1, st2, rs1, rs2;
    uint64_t h1 = 0, m1 = 0, h2 = 0, m2 = 0;
    CHECK_TRUE(run_once(st1, rs1, h1, m1));
    CHECK_TRUE(run_once(st2, rs2, h2, m2));
    CHECK_TRUE(st1 == st2);
    CHECK_TRUE(rs1 == rs2);
    CHECK_TRUE(h1 == h2 && m1 == m2);

    // Lifecycle close.
    rt.close();
    CHECK_TRUE(rt.closed());
    GetResult closed = rt.get_page(a1, key);
    CHECK_TRUE(closed.status.code == StatusCode::Rejected);
    CHECK_TRUE(closed.status.reason == "closed");
}

// -----------------------------------------------------------------------------
// Planner guards / receipt tamper
// -----------------------------------------------------------------------------

void test_plan_guards_and_tamper() {
    const AttentionInput small = make_structured_input(32, 8, 4, 2);
    RuntimeConfig cfg = structured_config();
    cfg.tokens_per_page = 16;
    cfg.constraints.global_byte_ratio = 1.5;
    const RuntimePlan plan = plan_attention(small, cfg);
    CHECK_TRUE(plan.status.ok());
    CHECK_TRUE(plan.token == "OBSERVED");
    CHECK_TRUE(plan.fixture_label == "SYNTHETIC");
    CHECK_TRUE(plan.data_provenance.rfind("SYNTHETIC", 0) == 0);
    CHECK_TRUE(plan.query_provenance.rfind("SYNTHETIC", 0) == 0);
    CHECK_TRUE(plan.layers == 1 && plan.heads == 2 && plan.units == 2);
    CHECK_TRUE(plan.tokens_per_page == 16);
    CHECK_TRUE(plan.budget_satisfied);
    CHECK_TRUE(plan.planned_bytes <= plan.budget_bytes);
    CHECK_TRUE(plan.assignments.size() == 2);
    CHECK_TRUE(plan.plan_sha256.size() == 64);
    CHECK_TRUE(plan.receipt_sha256.size() == 64);
    CHECK_TRUE(plan.plan_canonical_json.find("\"arch\":\"R292-kv-attention-runtime\"") !=
               std::string::npos);
    CHECK_TRUE(sha256_hex(plan.plan_canonical_json) == plan.plan_sha256);
    CHECK_TRUE(sha256_hex(plan.receipt_json) == plan.receipt_sha256);
    CHECK_TRUE(verify_plan_receipt(plan));
    std::string integrity_reason;
    CHECK_TRUE(plan_integrity_status(plan, &integrity_reason) == StatusCode::Ok);

    bool has_uniform = false, has_static = false, has_kvre = false, has_kvql = false;
    for (const RuntimeControl & c : plan.controls) {
        if (c.id == "uniform") has_uniform = c.status.ok();
        if (c.id == "static") has_static = c.status.ok();
        if (c.id == "uniform-kvre" || c.id == "static-kvre") {
            has_kvre = has_kvre || c.status.ok();
        }
        if (c.id == "uniform-kvql" || c.id == "static-kvql") {
            has_kvql = has_kvql || c.status.ok();
        }
        CHECK_TRUE(c.codec_per_unit.empty() ||
                   c.codec_per_unit.size() == plan.assignments.size());
    }
    CHECK_TRUE(has_uniform && has_static && has_kvre && has_kvql);

    // Determinism.
    const RuntimePlan again = plan_attention(small, cfg);
    CHECK_TRUE(again.plan_canonical_json == plan.plan_canonical_json);
    CHECK_TRUE(again.plan_sha256 == plan.plan_sha256);
    CHECK_TRUE(again.receipt_json == plan.receipt_json);
    CHECK_TRUE(again.receipt_sha256 == plan.receipt_sha256);

    // Plan/receipt tamper detection.
    RuntimePlan tampered = plan;
    tampered.assignments[0].codec_id += "-tamper";
    CHECK_TRUE(!verify_plan_receipt(tampered));
    CHECK_TRUE(plan_integrity_status(tampered, &integrity_reason) ==
               StatusCode::NoData);
    CHECK_TRUE(integrity_reason == "tampered-receipt");
    RuntimePlan tampered2 = plan;
    tampered2.receipt_sha256[0] = tampered2.receipt_sha256[0] == '0' ? '1' : '0';
    CHECK_TRUE(!verify_plan_receipt(tampered2));
    RuntimePlan tampered3 = plan;
    tampered3.plan_canonical_json += " ";
    CHECK_TRUE(!verify_plan_receipt(tampered3));

    // Failed plans are still sealed and typed.
    RuntimeConfig nobudget = cfg;
    nobudget.constraints = kvap::KvPolicyConstraints{};
    RuntimePlan p = plan_attention(small, nobudget);
    CHECK_TRUE(p.status.code == StatusCode::NoData);
    CHECK_PREFIX(p.token, "NODATA:");
    CHECK_TRUE(verify_plan_receipt(p));

    RuntimeConfig tight = cfg;
    tight.constraints.global_byte_ratio = 0.0;
    tight.constraints.byte_budget = 10;
    p = plan_attention(small, tight);
    CHECK_TRUE(p.status.code == StatusCode::Rejected);
    CHECK_PREFIX(p.token, "RED:");
    CHECK_TRUE(verify_plan_receipt(p));

    RuntimeConfig page_bad = cfg;
    page_bad.tokens_per_page = 24;
    p = plan_attention(small, page_bad);
    CHECK_PREFIX(p.token, "RED:page-shape");

    RuntimeConfig crit_bad = cfg;
    crit_bad.attention_critical = {kvap::KvPolicyUnitId{9, 9}};
    p = plan_attention(small, crit_bad);
    CHECK_PREFIX(p.token, "RED:unknown-critical-unit");

    RuntimeConfig pin_bad = cfg;
    pin_bad.constraints.pinned_lossless = {kvap::KvPolicyUnitId{9, 9}};
    p = plan_attention(small, pin_bad);
    CHECK_PREFIX(p.token, "RED:unknown-pinned-unit");

    RuntimeConfig bad_weights = cfg;
    bad_weights.policy.weights = kvap::KvPolicyWeights{0, 0, 0, 0};
    p = plan_attention(small, bad_weights);
    CHECK_PREFIX(p.token, "RED:invalid-weights");

    RuntimeConfig non_del = cfg;
    non_del.deletion_free = false;
    p = plan_attention(small, non_del);
    CHECK_PREFIX(p.token, "RED:deletion-free-required");

    RuntimeConfig bad_codec = cfg;
    bad_codec.codec_ids = {"no-such-codec"};
    p = plan_attention(small, bad_codec);
    CHECK_PREFIX(p.token, "RED:unknown-codec");

    AttentionInput bad_input = small;
    bad_input.keys[0] = std::numeric_limits<float>::quiet_NaN();
    p = plan_attention(bad_input, cfg);
    CHECK_TRUE(p.status.code == StatusCode::Rejected);
    CHECK_PREFIX(p.token, "RED:");
    CHECK_TRUE(verify_plan_receipt(p));

    AttentionInput empty;
    p = plan_attention(empty, cfg);
    CHECK_TRUE(!p.status.ok());
    CHECK_TRUE(p.status.code == StatusCode::NoData || p.status.code == StatusCode::Rejected);
    CHECK_TRUE(verify_plan_receipt(p));

    // Simulation fail-closed guards.
    SimulationReport sr = simulate_long_context(small, nobudget);
    CHECK_TRUE(sr.status.code == StatusCode::NoData);
    CHECK_PREFIX(sr.token, "NODATA:");
    CHECK_TRUE(verify_report_receipt(sr));
    sr = simulate_long_context(bad_input, cfg);
    CHECK_TRUE(sr.status.code == StatusCode::Rejected);
    CHECK_PREFIX(sr.token, "RED:");
    CHECK_TRUE(verify_report_receipt(sr));
    sr = simulate_long_context(small, non_del);
    CHECK_TRUE(sr.status.code == StatusCode::Rejected);
    CHECK_TRUE(verify_report_receipt(sr));

    // Lossless-only planning: sealed identity cost matches cold storage bytes
    // exactly, and attention metrics are exact zero.
    RuntimeConfig idcfg = cfg;
    idcfg.codec_ids = {"identity_fp32"};
    idcfg.constraints = kvap::KvPolicyConstraints{};
    idcfg.constraints.byte_budget = 6000;
    const RuntimePlan ip = plan_attention(small, idcfg);
    CHECK_TRUE(ip.status.ok());
    // tokens_per_page=16, dim=8 => config_len 36, guard/page 209 bytes;
    // each unit is 2048 raw + 2*209 sealed bytes, two units => 4932.
    CHECK_TRUE(ip.planned_bytes == 4932);
    const SimulationReport isim = simulate_long_context(small, idcfg);
    CHECK_TRUE(isim.status.ok());
    CHECK_TRUE(verify_report_receipt(isim));
    const StrategyMetrics * iaware = strategy_by_id(isim, "attention-aware");
    CHECK_TRUE(iaware != nullptr);
    if (iaware != nullptr) {
        CHECK_TRUE(iaware->status.ok());
        CHECK_TRUE(iaware->cold_stored_bytes == ip.planned_bytes);
        CHECK_TRUE(iaware->cold_stored_bytes <= ip.budget_bytes);
        CHECK_NEAR(iaware->mean_softmax_kl, 0.0, 0.0);
        CHECK_NEAR(iaware->v_output_relative_error, 0.0, 0.0);
    }
}

// -----------------------------------------------------------------------------
// End-to-end structured long-context simulation
// -----------------------------------------------------------------------------

void test_long_context_structured_simulation() {
    const AttentionInput input = make_structured_input(64, 8, 8, 4);
    const RuntimeConfig cfg = structured_config();
    const RuntimePlan plan = plan_attention(input, cfg);
    CHECK_TRUE(plan.status.ok());
    CHECK_TRUE(plan.informative);
    CHECK_TRUE(plan.win_claimed);
    CHECK_TRUE(!plan.symmetric_table);
    CHECK_TRUE(!plan.degraded_to_uniform);
    CHECK_TRUE(plan.raw_bytes == 64ull * 8 * 4 * 2 * 4);
    CHECK_TRUE(verify_plan_receipt(plan));

    const SimulationReport report = simulate_long_context(input, cfg);
    CHECK_TRUE(report.status.ok());
    CHECK_TRUE(report.token == "OBSERVED");
    CHECK_TRUE(report.fixture_label == "SYNTHETIC");
    CHECK_TRUE(report.data_provenance.rfind("SYNTHETIC", 0) == 0);
    CHECK_TRUE(report.query_provenance.rfind("SYNTHETIC", 0) == 0);
    CHECK_TRUE(report.layers == 1 && report.heads == 4 && report.units == 4);
    CHECK_TRUE(report.tokens == 64 && report.dim == 8 && report.queries == 8);
    CHECK_TRUE(report.tokens_per_page == 32 && report.pages_per_unit == 2);
    CHECK_TRUE(report.budget_bytes == plan.budget_bytes);
    CHECK_TRUE(report.budget_equal_for_all_strategies);
    CHECK_TRUE(report.plan_sha256 == plan.plan_sha256);
    CHECK_TRUE(report.plan_receipt_sha256 == plan.receipt_sha256);
    CHECK_TRUE(report.deletion_free);
    CHECK_TRUE(report.report_sha256.size() == 64);
    CHECK_TRUE(report.receipt_sha256.size() == 64);
    CHECK_TRUE(sha256_hex(report.report_canonical_json) == report.report_sha256);
    CHECK_TRUE(sha256_hex(report.receipt_json) == report.receipt_sha256);
    CHECK_TRUE(verify_report_receipt(report));
    std::string why;
    CHECK_TRUE(report_integrity_status(report, &why) == StatusCode::Ok);

    const StrategyMetrics * aware = strategy_by_id(report, "attention-aware");
    CHECK_TRUE(aware != nullptr);
    if (aware == nullptr) return;
    CHECK_TRUE(aware->status.ok());
    CHECK_TRUE(aware->codec_per_unit.size() == 4);
    bool vary = false;
    for (size_t i = 1; i < aware->codec_per_unit.size(); ++i) {
        if (aware->codec_per_unit[i] != aware->codec_per_unit[0]) vary = true;
    }
    CHECK_TRUE(vary);
    CHECK_TRUE(aware->cold_stored_bytes <= report.budget_bytes);
    CHECK_TRUE(aware->budget_satisfied);
    CHECK_TRUE(aware->byte_ratio > 1.0);
    CHECK_TRUE(aware->codec_wire_bytes > 0);
    CHECK_TRUE(aware->planned_unit_bytes == plan.planned_bytes);
    CHECK_TRUE(aware->cold_stored_bytes == plan.planned_bytes);
    CHECK_TRUE(aware->hits > 0 && aware->misses > 0);
    CHECK_TRUE(aware->requests == 64);
    CHECK_TRUE(aware->evictions >= 1);
    CHECK_TRUE(aware->prefetch_requests > 0);
    CHECK_TRUE(aware->prefetch_fills > 0);
    CHECK_TRUE(aware->prefetch_used > 0);
    CHECK_TRUE(aware->attention_critical_protections >= 1);
    CHECK_TRUE(aware->pinned_protections >= 1);
    CHECK_TRUE(aware->modeled_ticks > 0);
    CHECK_TRUE(aware->hot_pages_live >= 1);
    CHECK_TRUE(aware->peak_hot_bytes > 0);

    // Planner R240 metrics and end-to-end cache metrics agree exactly.
    CHECK_NEAR(plan.mean_softmax_kl, aware->mean_softmax_kl, 1e-12);
    CHECK_NEAR(plan.mean_output_relative_error,
               aware->v_output_relative_error, 1e-12);
    CHECK_NEAR(plan.mean_topk_retention, aware->mean_topk_retention, 1e-12);

    static const char * control_ids[] = {
        "uniform", "static", "uniform-kvre", "static-kvre",
        "uniform-kvql", "static-kvql"};
    for (const char * cid : control_ids) {
        const StrategyMetrics * cm = strategy_by_id(report, cid);
        CHECK_TRUE(cm != nullptr);
        if (cm == nullptr) continue;
        CHECK_TRUE(cm->status.ok());
        CHECK_TRUE(cm->budget_satisfied);
        CHECK_TRUE(cm->budget_bytes == report.budget_bytes);
        CHECK_TRUE(cm->cold_stored_bytes <= report.budget_bytes);
        CHECK_TRUE(aware->mean_softmax_kl + kTol < cm->mean_softmax_kl);
        CHECK_TRUE(aware->v_output_relative_error + kTol <
                   cm->v_output_relative_error);
        CHECK_TRUE(aware->mean_topk_retention >= 0.99);
        const ControlComparison * cmp = comparison_by_id(report, cid);
        CHECK_TRUE(cmp != nullptr);
        if (cmp != nullptr) {
            CHECK_TRUE(cmp->better_kl);
            CHECK_TRUE(cmp->better_output);
            CHECK_TRUE(cmp->strict_win);
        }
    }
    const StrategyMetrics * best = strategy_by_id(report, "best-single");
    CHECK_TRUE(best != nullptr && best->status.ok());
    CHECK_TRUE(report.attention_aware_win_claimed);
    CHECK_TRUE(report.comparisons.size() == 6);

    // Deterministic replay.
    const SimulationReport report2 = simulate_long_context(input, cfg);
    CHECK_TRUE(report2.report_canonical_json == report.report_canonical_json);
    CHECK_TRUE(report2.report_sha256 == report.report_sha256);
    CHECK_TRUE(report2.receipt_json == report.receipt_json);
    CHECK_TRUE(report2.receipt_sha256 == report.receipt_sha256);
    for (size_t i = 0; i < report.strategies.size(); ++i) {
        CHECK_TRUE(report.strategies[i].id == report2.strategies[i].id);
        CHECK_TRUE(report.strategies[i].cold_stored_bytes ==
                   report2.strategies[i].cold_stored_bytes);
        CHECK_TRUE(report.strategies[i].mean_softmax_kl ==
                   report2.strategies[i].mean_softmax_kl);
        CHECK_TRUE(report.strategies[i].hits == report2.strategies[i].hits);
        CHECK_TRUE(report.strategies[i].misses == report2.strategies[i].misses);
        CHECK_TRUE(report.strategies[i].prefetch_fills ==
                   report2.strategies[i].prefetch_fills);
    }

    // Report tamper detected.
    SimulationReport tampered = report;
    tampered.strategies[0].mean_softmax_kl += 1.0;
    CHECK_TRUE(!verify_report_receipt(tampered));
    CHECK_TRUE(report_integrity_status(tampered, &why) == StatusCode::NoData);
    CHECK_TRUE(why == "tampered-receipt");
    SimulationReport tampered2 = report;
    tampered2.receipt_sha256[0] = tampered2.receipt_sha256[0] == '0' ? '1' : '0';
    CHECK_TRUE(!verify_report_receipt(tampered2));

    std::printf("[structured] budget=%llu | aware bytes=%llu kl=%.6g out=%.6g "
                "topk=%.5f hits=%llu misses=%llu ev=%llu pf=%llu/%llu/%llu "
                "prot=%llu | static kl=%.6g out=%.6g | uniform kl=%.6g out=%.6g "
                "| uniform-kvre kl=%.6g out=%.6g | uniform-kvql kl=%.6g out=%.6g\n",
                (unsigned long long)report.budget_bytes,
                (unsigned long long)aware->cold_stored_bytes,
                aware->mean_softmax_kl, aware->v_output_relative_error,
                aware->mean_topk_retention, (unsigned long long)aware->hits,
                (unsigned long long)aware->misses,
                (unsigned long long)aware->evictions,
                (unsigned long long)aware->prefetch_requests,
                (unsigned long long)aware->prefetch_fills,
                (unsigned long long)aware->prefetch_used,
                (unsigned long long)aware->pinned_protections,
                strategy_by_id(report, "static")->mean_softmax_kl,
                strategy_by_id(report, "static")->v_output_relative_error,
                strategy_by_id(report, "uniform")->mean_softmax_kl,
                strategy_by_id(report, "uniform")->v_output_relative_error,
                strategy_by_id(report, "uniform-kvre")->mean_softmax_kl,
                strategy_by_id(report, "uniform-kvre")->v_output_relative_error,
                strategy_by_id(report, "uniform-kvql")->mean_softmax_kl,
                strategy_by_id(report, "uniform-kvql")->v_output_relative_error);
}

// -----------------------------------------------------------------------------
// Isotropic honest parity / no-win
// -----------------------------------------------------------------------------

void test_long_context_isotropic_parity() {
    const AttentionInput input = make_isotropic_input(64, 8, 8, 4);
    const RuntimeConfig cfg = structured_config();
    const RuntimePlan plan = plan_attention(input, cfg);
    CHECK_TRUE(plan.status.ok());
    CHECK_TRUE(plan.symmetric_table);
    CHECK_TRUE(plan.degraded_to_uniform);
    CHECK_TRUE(!plan.informative);
    CHECK_TRUE(!plan.win_claimed);
    CHECK_TRUE(plan.assignments.size() == 4);
    for (size_t i = 1; i < plan.assignments.size(); ++i) {
        CHECK_TRUE(plan.assignments[i].codec_id == plan.assignments[0].codec_id);
    }
    CHECK_TRUE(verify_plan_receipt(plan));

    const SimulationReport report = simulate_long_context(input, cfg);
    CHECK_TRUE(report.status.ok());
    CHECK_TRUE(report.fixture_label == "SYNTHETIC");
    CHECK_TRUE(report.budget_equal_for_all_strategies);
    CHECK_TRUE(!report.attention_aware_win_claimed);
    CHECK_TRUE(verify_report_receipt(report));
    const StrategyMetrics * aware = strategy_by_id(report, "attention-aware");
    const StrategyMetrics * uniform = strategy_by_id(report, "uniform");
    CHECK_TRUE(aware != nullptr && uniform != nullptr);
    if (aware != nullptr && uniform != nullptr) {
        CHECK_TRUE(aware->status.ok() && uniform->status.ok());
        CHECK_TRUE(aware->codec_per_unit == uniform->codec_per_unit);
        CHECK_TRUE(aware->cold_stored_bytes == uniform->cold_stored_bytes);
        CHECK_NEAR(aware->mean_softmax_kl, uniform->mean_softmax_kl, 0.0);
        CHECK_NEAR(aware->v_output_relative_error,
                   uniform->v_output_relative_error, 0.0);
        CHECK_NEAR(aware->mean_topk_retention,
                   uniform->mean_topk_retention, 0.0);
        CHECK_TRUE(aware->hits == uniform->hits);
        CHECK_TRUE(aware->misses == uniform->misses);
        CHECK_TRUE(aware->prefetch_fills == uniform->prefetch_fills);
        CHECK_TRUE(aware->budget_satisfied && uniform->budget_satisfied);
    }
    for (const ControlComparison & c : report.comparisons) {
        CHECK_TRUE(!c.strict_win);
    }
    const SimulationReport again = simulate_long_context(input, cfg);
    CHECK_TRUE(again.report_sha256 == report.report_sha256);
    CHECK_TRUE(again.receipt_sha256 == report.receipt_sha256);
    std::printf("[isotropic] bytes=%llu kl=%.6g out=%.6g informative=%d win=%d\n",
                (unsigned long long)(aware ? aware->cold_stored_bytes : 0),
                aware ? aware->mean_softmax_kl : 0.0,
                aware ? aware->v_output_relative_error : 0.0,
                int(plan.informative), int(report.attention_aware_win_claimed));
}

// -----------------------------------------------------------------------------
// KVMP v2 opt-in catalog / wire / guards (R385)
// -----------------------------------------------------------------------------

struct V2Fixture {
    const char * name;
    uint32_t tokens;
    uint32_t dim;
    std::vector<float> data;
};

void test_kvmp_v2_catalog_wire() {
    const std::vector<CodecSpec> & v2cat = kvmp_v2_codec_catalog();
    CHECK_TRUE(v2cat.size() == 5);
    const std::vector<std::string> defaults = default_codec_ids();
    for (const CodecSpec & s : v2cat) {
        CHECK_TRUE(s.family == "kvmp");
        CHECK_TRUE(!s.lossless);
        CHECK_TRUE(find_codec(s.id) != nullptr);
        // Opt-in: the additive catalog is never in the default set.
        CHECK_TRUE(std::find(defaults.begin(), defaults.end(), s.id) ==
                   defaults.end());
    }
    // Legacy entries keep their exact R292 meaning.
    CHECK_TRUE(find_codec("kvmp_b8") != nullptr);
    CHECK_TRUE(find_codec("kvmp_b8")->nominal_bits == 8);
    CHECK_TRUE(find_codec("kvmp_b4") != nullptr);
    CHECK_TRUE(find_codec("kvmp_b4")->nominal_bits == 4);
    CHECK_TRUE(find_codec("kvmp_b8_v2") != nullptr);
    CHECK_TRUE(find_codec("kvmp_b8_v2")->nominal_bits == 8);
    CHECK_TRUE(find_codec("kvmp_b10_v2")->nominal_bits == 10);
    CHECK_TRUE(find_codec("kvmp_b12_v2")->nominal_bits == 12);
    CHECK_TRUE(find_codec("kvmp_b16_v2")->nominal_bits == 16);

    // Config validation accepts the opt-in IDs and keeps duplicate rejection.
    {
        RuntimeConfig v2cfg;
        std::string why;
        v2cfg.codec_ids = {"kvmp_b8_v2", "kvmp_b10_v2"};
        CHECK_TRUE(validate_config(v2cfg, &why) == StatusCode::Ok);
        v2cfg.codec_ids = {"kvmp_b8_v2", "kvmp_b8_v2"};
        CHECK_TRUE(validate_config(v2cfg, &why) == StatusCode::Rejected);
        CHECK_TRUE(why == "duplicate-codec");
        CHECK_TRUE(config_canonical(v2cfg).find("kvmp_b8_v2") != std::string::npos);
    }

    // R292 v1 wire digests are locked byte-identical (captured from the R292
    // objects before this change; the v1 mapping is untouched).
    {
        const std::vector<float> lock_data = make_block(32, 8, 7);
        struct DigestLock {
            const char * id;
            size_t size;
            const char * sha256;
        };
        static const DigestLock locks[] = {
            {"kvmp_b8", 843,
             "4c40ef002e3169dddb13c900da99609d3ad0084130abafb23e7499209f91c3ee"},
            {"kvmp_b4", 256,
             "684dc02c5c7b6a27ec2929c40a0a0fb3091190c424cb40efc58104ad8ef07239"},
        };
        for (const DigestLock & l : locks) {
            std::vector<uint8_t> wire;
            CHECK_TRUE(encode_matrix(l.id, lock_data.data(), 32, 8, wire) ==
                       StatusCode::Ok);
            CHECK_TRUE(wire.size() == l.size);
            CHECK_TRUE(sha256_hex(std::string(wire.begin(), wire.end())) ==
                       l.sha256);
        }
    }

    const std::vector<V2Fixture> fixtures = {
        {"structured", 32, 8, make_block(32, 8, 7)},
        {"pseudo-random", 32, 8, make_pseudo_random(32, 8, 0x385385ULL)},
    };
    for (const V2Fixture & f : fixtures) {
        for (const CodecSpec & spec : v2cat) {
            std::vector<uint8_t> wire;
            double rel = -1.0;
            bool lossless = false;
            CHECK_TRUE(encode_matrix(spec.id, f.data.data(), f.tokens, f.dim,
                                     wire, &rel, &lossless) == StatusCode::Ok);
            if (wire.empty()) continue;
            CHECK_TRUE(std::isfinite(rel) && rel >= 0.0);
            CHECK_TRUE(rel <= v2_error_budget(spec.nominal_bits) *
                                    (1.0 + 1e-9) + 1e-12);
            std::vector<float> dec;
            CHECK_TRUE(decode_matrix(spec.id, wire.data(), wire.size(),
                                     f.tokens, f.dim, dec) == StatusCode::Ok);
            CHECK_TRUE(dec.size() == f.data.size());
            CHECK_TRUE(all_finite(dec));
            CHECK_NEAR(relative_frobenius(f.data, dec), rel, 1e-12);
            if (lossless) CHECK_TRUE(same_floats(f.data, dec));

            // Deterministic replay.
            std::vector<uint8_t> again;
            CHECK_TRUE(encode_matrix(spec.id, f.data.data(), f.tokens, f.dim,
                                     again) == StatusCode::Ok);
            CHECK_TRUE(again == wire);

            // Version validation: a v2 lane rejects a downgraded v1 mixed
            // header; the canonical v1 exact raw lane stays valid.
            if (wire_version_of(wire) == 2) {
                std::vector<uint8_t> downgraded = wire;
                downgraded[4] = 1;
                downgraded[5] = 0;
                std::vector<float> tmp;
                CHECK_TRUE(decode_matrix(spec.id, downgraded.data(),
                                         downgraded.size(), f.tokens, f.dim,
                                         tmp) != StatusCode::Ok);
                // Legacy v1 IDs keep their permissive R292 behavior.
                CHECK_TRUE(decode_matrix("kvmp_b8", wire.data(), wire.size(),
                                         f.tokens, f.dim, tmp) ==
                           StatusCode::Ok);
            } else {
                CHECK_TRUE(lossless);
                CHECK_TRUE((wire[6] & 0x02u) != 0); // exact raw lane
            }

            // Tamper / truncation / shape / null guards fail closed.
            std::vector<uint8_t> tampered = wire;
            tampered[tampered.size() / 2] ^= 0xffu;
            std::vector<float> tmp;
            CHECK_TRUE(decode_matrix(spec.id, tampered.data(), tampered.size(),
                                     f.tokens, f.dim, tmp) != StatusCode::Ok);
            CHECK_TRUE(decode_matrix(spec.id, wire.data(), wire.size() - 1,
                                     f.tokens, f.dim, tmp) != StatusCode::Ok);
            CHECK_TRUE(decode_matrix(spec.id, wire.data(), wire.size(),
                                     f.tokens * 2, f.dim, tmp) != StatusCode::Ok);
            CHECK_TRUE(decode_matrix(spec.id, nullptr, 0, f.tokens, f.dim,
                                     tmp) != StatusCode::Ok);
        }
    }

    // Matched-budget wire ratio v2 vs v1 (same nominal bits / error budget).
    for (const V2Fixture & f : fixtures) {
        std::vector<uint8_t> w8v1, w8v2, w4v1, w4v2;
        double r8v1 = 0.0, r8v2 = 0.0, r4v1 = 0.0, r4v2 = 0.0;
        CHECK_TRUE(encode_matrix("kvmp_b8", f.data.data(), f.tokens, f.dim,
                                 w8v1, &r8v1) == StatusCode::Ok);
        CHECK_TRUE(encode_matrix("kvmp_b8_v2", f.data.data(), f.tokens, f.dim,
                                 w8v2, &r8v2) == StatusCode::Ok);
        CHECK_TRUE(encode_matrix("kvmp_b4", f.data.data(), f.tokens, f.dim,
                                 w4v1, &r4v1) == StatusCode::Ok);
        CHECK_TRUE(encode_matrix("kvmp_b4_v2", f.data.data(), f.tokens, f.dim,
                                 w4v2, &r4v2) == StatusCode::Ok);
        CHECK_TRUE(w8v2.size() <= w8v1.size());
        CHECK_TRUE(w4v2.size() <= w4v1.size());
        // A genuine v1 mixed wire is not accepted by a v2 lane (raw lane excepted).
        if (wire_version_of(w8v1) == 1 && (w8v1[6] & 0x02u) == 0) {
            std::vector<float> tmp;
            CHECK_TRUE(decode_matrix("kvmp_b8_v2", w8v1.data(), w8v1.size(),
                                     f.tokens, f.dim, tmp) != StatusCode::Ok);
        }
        const double gain8 = w8v1.empty()
                                 ? 0.0
                                 : 1.0 - double(w8v2.size()) / double(w8v1.size());
        const double gain4 = w4v1.empty()
                                 ? 0.0
                                 : 1.0 - double(w4v2.size()) / double(w4v1.size());
        std::printf("[v2:%s] b8 v1=%zu v2=%zu gain=%+.1f%% err=%.6g/%.6g | "
                    "b4 v1=%zu v2=%zu gain=%+.1f%% err=%.6g/%.6g\n",
                    f.name, w8v1.size(), w8v2.size(), 100.0 * gain8, r8v1,
                    r8v2, w4v1.size(), w4v2.size(), 100.0 * gain4, r4v1, r4v2);
        if (std::string(f.name) == "structured") {
            CHECK_TRUE(w8v2.size() < w8v1.size());
        }
        // Honest negative: 4-bit byte gains are marginal.
        CHECK_TRUE(gain4 < 0.05);
    }

    // Honest negative: the 64-byte header + 32-byte trailer dominate a tiny
    // payload, so the v2 metadata gain is bounded.
    const std::vector<float> tiny = make_block(2, 8, 3);
    std::vector<uint8_t> t1, t2;
    CHECK_TRUE(encode_matrix("kvmp_b8", tiny.data(), 2, 8, t1) == StatusCode::Ok);
    CHECK_TRUE(encode_matrix("kvmp_b8_v2", tiny.data(), 2, 8, t2) == StatusCode::Ok);
    CHECK_TRUE(t2.size() <= t1.size());
    CHECK_TRUE(t2.size() >= 64u + 32u);
    std::printf("[v2:tiny] b8 v1=%zu v2=%zu gain=%+.1f%%\n", t1.size(), t2.size(),
                t1.empty() ? 0.0 : 100.0 * (1.0 - double(t2.size()) / double(t1.size())));

    // Raw fallback stays the canonical v1 raw lane and is exact. Subnormal-magnitude
    // values underflow the fp16 tile scale, so the error budget can only be met
    // by raw tiles and the whole-buffer exact lane wins.
    const std::vector<float> raw_fixture = {1e-9f, -2e-9f, 3e-9f, -4e-9f};
    std::vector<uint8_t> raw_wire;
    bool raw_lossless = false;
    CHECK_TRUE(encode_matrix("kvmp_b16_v2", raw_fixture.data(), 1, 4, raw_wire,
                             nullptr, &raw_lossless) == StatusCode::Ok);
    CHECK_TRUE(raw_lossless);
    CHECK_TRUE(wire_version_of(raw_wire) == 1);
    CHECK_TRUE((raw_wire[6] & 0x02u) != 0);
    std::vector<float> raw_back;
    CHECK_TRUE(decode_matrix("kvmp_b16_v2", raw_wire.data(), raw_wire.size(), 1,
                             4, raw_back) == StatusCode::Ok);
    CHECK_TRUE(same_floats(raw_fixture, raw_back));
}

void test_kvmp_v2_runtime_guards() {
    RuntimeConfig cfg = cache_config();
    CreateResult cr = AttentionKvRuntime::create(cfg, 1, 1, 32, 8);
    CHECK_TRUE(cr.status.ok());
    if (!cr.status.ok()) return;
    AttentionKvRuntime & rt = *cr.runtime;
    const AccessContext owner = access_for("t-v2", "s-v2");
    const std::vector<float> k = make_block(32, 8, 11);
    const std::vector<float> v = make_block(32, 8, 12, 1.0f);
    const PageKey key{0, 0, 0};
    const StoreResult sr =
        rt.store_page(owner, key, k, v, "kvmp_b8_v2", true, true, false);
    CHECK_TRUE(sr.status.ok());
    CHECK_TRUE(sr.codec_id == "kvmp_b8_v2");
    CHECK_TRUE(sr.envelope_bytes > sr.codec_wire_bytes);
    CHECK_TRUE(rt.metrics().stores == 1);
    CHECK_TRUE(rt.metrics().codec_wire_bytes == sr.codec_wire_bytes);
    CHECK_TRUE(rt.metrics().raw_bytes == sr.raw_bytes);

    const GetResult gr = rt.get_page(owner, key);
    CHECK_TRUE(gr.status.ok());
    CHECK_TRUE(gr.keys.size() == k.size());
    CHECK_TRUE(gr.values.size() == v.size());
    CHECK_TRUE(all_finite(gr.keys) && all_finite(gr.values));
    CHECK_TRUE(relative_frobenius(k, gr.keys) <= 0.006 * (1.0 + 1e-9) + 1e-12);
    CHECK_TRUE(relative_frobenius(v, gr.values) <= 0.006 * (1.0 + 1e-9) + 1e-12);

    PageInfo info;
    CHECK_TRUE(rt.page_info(owner, key, info).ok());
    CHECK_TRUE(info.codec_id == "kvmp_b8_v2");
    CHECK_TRUE(info.pinned);
    CHECK_TRUE(info.attention_critical);

    // Ownership guard.
    const GetResult denied = rt.get_page(access_for("other", "s"), key);
    CHECK_TRUE(!denied.status.ok());

    // Bit-tamper guard: replace the envelope keeping stale metadata, drop the
    // hot copy so the cold path must authenticate it.
    const std::vector<uint8_t> * env = rt.debug_envelope(owner, key);
    CHECK_TRUE(env != nullptr);
    if (env != nullptr) {
        std::vector<uint8_t> bad = *env;
        bad[bad.size() / 2] ^= 0x5au;
        CHECK_TRUE(rt.debug_replace_envelope(owner, key, bad, false));
        CHECK_TRUE(rt.unpin_page(owner, key).ok());
        CHECK_TRUE(rt.set_attention_critical(owner, key, false).ok());
        CHECK_TRUE(rt.clear_hot().ok());
        const GetResult tampered = rt.get_page(owner, key);
        CHECK_TRUE(!tampered.status.ok());
        CHECK_TRUE(rt.metrics().tamper_detections >= 1);
    }

    // Over-budget envelope is rejected at ingest (256 is the min valid cap).
    RuntimeConfig small = cache_config();
    small.max_envelope_bytes = 256;
    CreateResult cr2 = AttentionKvRuntime::create(small, 1, 1, 32, 8);
    CHECK_TRUE(cr2.status.ok());
    if (cr2.status.ok()) {
        const StoreResult over =
            cr2.runtime->store_page(owner, key, k, v, "kvmp_b8_v2");
        CHECK_TRUE(!over.status.ok());
        CHECK_TRUE(over.status.code == StatusCode::Rejected);
    }
}

void test_kvmp_v2_plan_selection() {
    const AttentionInput input = make_structured_input(64, 8, 8, 1);
    RuntimeConfig cfg = structured_config();
    cfg.constraints.global_byte_ratio = 0.0;
    cfg.constraints.byte_budget = 1ull << 20;

    cfg.codec_ids = {"kvmp_b8"};
    const RuntimePlan p1 = plan_attention(input, cfg);
    CHECK_TRUE(p1.status.ok());
    cfg.codec_ids = {"kvmp_b8_v2"};
    const RuntimePlan p2 = plan_attention(input, cfg);
    CHECK_TRUE(p2.status.ok());
    std::printf("[v2:select] v1 plan bytes=%llu kl=%.6g | v2 plan bytes=%llu "
                "kl=%.6g\n",
                (unsigned long long)p1.planned_bytes, p1.mean_softmax_kl,
                (unsigned long long)p2.planned_bytes, p2.mean_softmax_kl);
    CHECK_TRUE(p2.planned_bytes <= p1.planned_bytes);
    if (p2.planned_bytes < p1.planned_bytes) {
        // Midpoint budget: the v1 lane no longer fits, the v2 lane does.
        RuntimeConfig mid = cfg;
        mid.codec_ids = {"kvmp_b8", "kvmp_b8_v2"};
        mid.constraints.byte_budget =
            (p1.planned_bytes + p2.planned_bytes) / 2;
        const RuntimePlan pm = plan_attention(input, mid);
        CHECK_TRUE(pm.status.ok());
        CHECK_TRUE(pm.budget_satisfied);
        CHECK_TRUE(pm.assignments.size() == 1);
        if (pm.assignments.size() == 1) {
            CHECK_TRUE(pm.assignments[0].codec_id == "kvmp_b8_v2");
        }
        CHECK_TRUE(pm.planned_bytes <= mid.constraints.byte_budget);
        CHECK_TRUE(pm.mean_softmax_kl <= p1.mean_softmax_kl + 1e-12);

        const SimulationReport sim = simulate_long_context(input, mid);
        CHECK_TRUE(sim.status.ok());
        CHECK_TRUE(verify_report_receipt(sim));
        const StrategyMetrics * aware = strategy_by_id(sim, "attention-aware");
        CHECK_TRUE(aware != nullptr);
        if (aware != nullptr) {
            CHECK_TRUE(aware->status.ok());
            CHECK_TRUE(aware->budget_satisfied);
            CHECK_TRUE(std::find(aware->codec_per_unit.begin(),
                                 aware->codec_per_unit.end(),
                                 "kvmp_b8_v2") != aware->codec_per_unit.end());
        }
        const SimulationReport sim2 = simulate_long_context(input, mid);
        CHECK_TRUE(sim2.report_sha256 == sim.report_sha256);
        CHECK_TRUE(sim2.receipt_sha256 == sim.receipt_sha256);

        // Over-budget guard: one byte below the v2 cost fails closed.
        RuntimeConfig tight = cfg;
        tight.codec_ids = {"kvmp_b8_v2"};
        tight.constraints.byte_budget = p2.planned_bytes - 1;
        const RuntimePlan pt = plan_attention(input, tight);
        CHECK_TRUE(!pt.status.ok());
        CHECK_TRUE(!pt.budget_satisfied);
    }

    // v2-only simulation stays receipt-verifiable.
    {
        RuntimeConfig v2only = cfg;
        v2only.codec_ids = {"kvmp_b8_v2", "kvmp_b10_v2"};
        const SimulationReport s2 = simulate_long_context(input, v2only);
        CHECK_TRUE(s2.status.ok());
        CHECK_TRUE(verify_report_receipt(s2));
        const SimulationReport s2b = simulate_long_context(input, v2only);
        CHECK_TRUE(s2b.report_sha256 == s2.report_sha256);
    }

    // Honest negative: isotropic data stays symmetric / no win even when the
    // v2 lanes are offered.
    const AttentionInput iso = make_isotropic_input(64, 8, 8, 1);
    RuntimeConfig icfg = structured_config();
    icfg.codec_ids = {"kvmp_b8", "kvmp_b8_v2", "kvmp_b10_v2"};
    const RuntimePlan ip = plan_attention(iso, icfg);
    CHECK_TRUE(ip.status.ok());
    CHECK_TRUE(ip.symmetric_table);
    CHECK_TRUE(ip.degraded_to_uniform);
    CHECK_TRUE(!ip.win_claimed);
    const SimulationReport isim = simulate_long_context(iso, icfg);
    CHECK_TRUE(isim.status.ok());
    CHECK_TRUE(!isim.attention_aware_win_claimed);
    for (const ControlComparison & c : isim.comparisons) CHECK_TRUE(!c.strict_win);
}

void test_kvmp_v2_captured_readonly() {
    const std::string path = kvae::default_capture_path();
    const std::string before = file_sha256(path);
    const kvae::CapturedKvResult loaded = kvae::load_captured_kv_file(path);
    if (!loaded.status.ok()) {
        std::printf("[v2:captured] typed %s - read-only capture unavailable, "
                    "skipped\n", loaded.status.token().c_str());
        CHECK_TRUE(!loaded.status.reason.empty());
        return;
    }
    const kvae::CapturedKvBundle & bundle = loaded.bundle;
    uint64_t v1_bytes = 0;
    uint64_t v2_bytes = 0;
    double max_rel = 0.0;
    uint32_t matrices = 0;
    for (const kvae::CapturedKvSlot & slot : bundle.layers) {
        if (slot.rows == 0 || slot.cols == 0) continue;
        for (const std::vector<float> * m : {&slot.keys, &slot.values}) {
            if (m->size() != size_t(slot.rows) * slot.cols) continue;
            std::vector<uint8_t> w1, w2;
            double r2 = 0.0;
            CHECK_TRUE(encode_matrix("kvmp_b8", m->data(), slot.rows, slot.cols,
                                     w1) == StatusCode::Ok);
            CHECK_TRUE(encode_matrix("kvmp_b8_v2", m->data(), slot.rows,
                                     slot.cols, w2, &r2) == StatusCode::Ok);
            v1_bytes += w1.size();
            v2_bytes += w2.size();
            if (r2 > max_rel) max_rel = r2;
            ++matrices;
        }
    }
    CHECK_TRUE(matrices > 0);
    CHECK_TRUE(v1_bytes > 0);
    CHECK_TRUE(v2_bytes <= v1_bytes);
    CHECK_TRUE(max_rel <= 0.006 * (1.0 + 1e-9) + 1e-12);
    std::printf("[v2:captured] OBSERVED read-only matrices=%u kvmp_b8 v1=%llu "
                "v2=%llu gain=%+.1f%% max_rel=%.6g sha256=%.16s...\n",
                matrices, (unsigned long long)v1_bytes,
                (unsigned long long)v2_bytes,
                v1_bytes == 0 ? 0.0
                              : 100.0 * (1.0 - double(v2_bytes) / double(v1_bytes)),
                max_rel, bundle.sha256.c_str());
    CHECK_TRUE(file_sha256(path) == before);
}

// -----------------------------------------------------------------------------
// Optional read-only R214 capture (queries stay SYNTHETIC)
// -----------------------------------------------------------------------------

void test_captured_readonly() {
    const std::string path = kvae::default_capture_path();
    const std::string before = file_sha256(path);
    const kvae::CapturedKvResult loaded = kvae::load_captured_kv_file(path);
    if (!loaded.status.ok()) {
        std::printf("[captured] typed %s - read-only capture unavailable, "
                    "skipped\n", loaded.status.token().c_str());
        CHECK_TRUE(!loaded.status.reason.empty());
        return;
    }
    const kvae::CapturedKvBundle & bundle = loaded.bundle;
    CHECK_TRUE(bundle.slots > 0);
    CHECK_TRUE(bundle.n_head_kv > 0 && bundle.head_dim > 0);
    AttentionInput in;
    kvae::CaptureQuerySpec qspec;
    qspec.queries = 1;
    qspec.seed = 0x5232393243415031ULL; // "R292CAP1"
    const kvae::Status ms = kvae::make_capture_attention_input(bundle, 0, qspec, in);
    CHECK_TRUE(ms.ok());
    if (!ms.ok()) return;
    CHECK_TRUE(in.data_provenance.rfind("OBSERVED", 0) == 0);
    CHECK_TRUE(in.query_provenance.rfind("SYNTHETIC", 0) == 0);

    RuntimeConfig cfg;
    cfg.tokens_per_page = in.shape.tokens > 0 ? in.shape.tokens : 1;
    const uint64_t page_elems = uint64_t(cfg.tokens_per_page) * in.shape.dim * 2u;
    if (page_elems > cfg.max_page_elements) cfg.tokens_per_page = 1;
    cfg.top_k = std::min<uint32_t>(4, in.shape.tokens);
    cfg.hot_capacity_pages = 4;
    cfg.max_pages = 4096;
    cfg.constraints.global_byte_ratio = 1.3;
    cfg.policy.top_k = cfg.top_k;
    cfg.policy.weights.softmax_kl = 1.0;
    cfg.policy.weights.output_error = 0.0;
    cfg.policy.weights.logits_error = 0.0;
    cfg.policy.weights.topk_deficit = 0.0;
    cfg.codec_ids = {"identity_fp32", "kvql_rot8", "kvql_rot4", "kvre_fixed4"};

    const RuntimePlan plan = plan_attention(in, cfg);
    CHECK_TRUE(plan.status.ok());
    CHECK_TRUE(plan.fixture_label == "OBSERVED-CAPTURED");
    CHECK_TRUE(plan.data_provenance.rfind("OBSERVED", 0) == 0);
    CHECK_TRUE(plan.query_provenance.rfind("SYNTHETIC", 0) == 0);
    CHECK_TRUE(verify_plan_receipt(plan));
    const RuntimePlan again = plan_attention(in, cfg);
    CHECK_TRUE(again.plan_sha256 == plan.plan_sha256);
    CHECK_TRUE(again.receipt_sha256 == plan.receipt_sha256);
    const SimulationReport sim = simulate_long_context(in, cfg);
    CHECK_TRUE(sim.status.ok());
    CHECK_TRUE(sim.fixture_label == "OBSERVED-CAPTURED");
    CHECK_TRUE(sim.data_provenance.rfind("OBSERVED", 0) == 0);
    CHECK_TRUE(sim.query_provenance.rfind("SYNTHETIC", 0) == 0);
    CHECK_TRUE(verify_report_receipt(sim));
    std::printf("[captured] OBSERVED slots=%u heads=%u head_dim=%u cells=%u "
                "sha256=%.16s... plan=%.16s units=%u bytes=%llu sim=%.16s\n",
                bundle.slots, bundle.n_head_kv, bundle.head_dim, bundle.cells,
                bundle.sha256.c_str(), plan.plan_sha256.c_str(), plan.units,
                (unsigned long long)plan.planned_bytes,
                sim.report_sha256.c_str());
    CHECK_TRUE(file_sha256(path) == before);
}

} // namespace

int main() {
    test_metadata_status_catalog();
    test_codec_matrix_roundtrip();
    test_cache_guards_ownership_protection();
    test_plan_guards_and_tamper();
    test_long_context_structured_simulation();
    test_long_context_isotropic_parity();
    test_kvmp_v2_catalog_wire();
    test_kvmp_v2_runtime_guards();
    test_kvmp_v2_plan_selection();
    test_kvmp_v2_captured_readonly();
    test_captured_readonly();
    std::printf("%d checks, %d failures\n", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}
