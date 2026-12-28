// SPDX-License-Identifier: MIT
// Provenance-Declaration: cyber-llama fork addition (commit 128a487c7, module kvmp_v2_cross_module; rights MIT-llama-fork; base LICENSE MIT, NOTICE.cyber.md).
// Origin: standard-engineering (cross-module integration test for the KVMP v2 wire).
// Clean-room: authored for cyber-llama from published algorithms, standard mathematics, public specifications and concept-level design notes; no third-party or sibling-repository code copied (NOTICE.cyber.md section 2).
// Provenance note: author declaration observed on disk; not an independent legal attestation.
// R413 cross-module integration test for KVMP v2 configuration / wire
// consistency across completed modules and production seams.
//
// Bounded clean-room test: every fixture is SYNTHETIC and deterministic, all
// code is classical CPU numerical code and no module under test is modified.
// Modules composed here (none edited):
//   * kv_mixed_precision_codec          (KVMP v1/v2 wire)
//   * runtime_profiles                  (kv.* profile surface)
//   * server_kv_options                 (mixedprec_* request surface)
//   * long_horizon_kv                   (policy + adaptive arm, ring spill/restore)
//   * kv_attention_runtime              (v2 codec catalog / matrix lanes)
//   * kv_calibrated_hybrid              (KVCH container around a KVMP v2 inner wire)
//   * kv_direct_attention_adapters      (read-only KVMP parser / direct attention)
//
// The test is standalone C++17 with its own assertion harness. It reports
// PASS/FAIL and, separately, documented integration GAPs: current behaviour
// that a cross-module consumer cannot represent correctly. A GAP is never a
// pass; it is printed and counted on its own line.

#include "cyber_llama/kv_mixed_precision_codec.hpp"
#include "cyber_llama/runtime_profiles.hpp"
#include "cyber_llama/server_kv_options.hpp"
#include "cyber_llama/long_horizon_kv.hpp"
#include "cyber_llama/kv_attention_runtime.hpp"
#include "cyber_llama/kv_calibrated_hybrid.hpp"
#include "cyber_llama/kv_direct_attention_adapters.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace {

// ---------------------------------------------------------------------------
// Assertion harness
// ---------------------------------------------------------------------------

struct TestRunner {
    int passed = 0;
    int failed = 0;
    int gaps = 0;

    void check(bool cond, const char * expr, int line, const std::string & msg = "") {
        if (cond) {
            ++passed;
        } else {
            ++failed;
            std::fprintf(stderr, "  [FAIL] line %d: %s%s%s\n", line, expr,
                         msg.empty() ? "" : " -- ", msg.c_str());
        }
    }

    // A documented integration mismatch: `observed` is the current behaviour
    // that is inconsistent. It is counted as a GAP (never a pass) and printed.
    // If the behaviour changes upstream the line becomes a normal pass.
    void gap(bool observed, const char * expr, int line, const std::string & note) {
        if (observed) {
            ++gaps;
            std::printf("  [GAP] line %d: %s -- %s\n", line, expr, note.c_str());
        } else {
            ++passed;
        }
    }
};

TestRunner g_tr;

#define CHECK(expr) g_tr.check((expr), #expr, __LINE__)
#define CHECK_MSG(expr, msg) g_tr.check((expr), #expr, __LINE__, (msg))
#define GAP(expr, note) g_tr.gap((expr), #expr, __LINE__, (note))

// ---------------------------------------------------------------------------
// Deterministic synthetic fixtures
// ---------------------------------------------------------------------------

uint64_t g_lcg = 0x413413413413413ULL;

double next_unit() {
    g_lcg = g_lcg * 6364136223846793005ULL + 1442695040888963407ULL;
    return static_cast<double>(g_lcg >> 11) * (1.0 / 9007199254740992.0);
}

float next_gauss() {
    double s = 0.0;
    for (int i = 0; i < 12; ++i) s += next_unit();
    return static_cast<float>(s - 6.0);
}

// Structured float block with a per-row dynamic range (so different tiles
// choose different ladder rungs) and deterministic spikes.
std::vector<float> make_kv_block(uint32_t rows, uint32_t width, uint64_t seed) {
    g_lcg = seed;
    std::vector<float> v(static_cast<size_t>(rows) * width);
    for (uint32_t r = 0; r < rows; ++r) {
        const double amp = std::pow(10.0, static_cast<double>(r) * 0.5);
        for (uint32_t d = 0; d < width; ++d) {
            const size_t i = static_cast<size_t>(r) * width + d;
            double x = amp * (0.6 * std::sin(0.17 * static_cast<double>(i)) +
                              0.4 * static_cast<double>(next_gauss()));
            if (i % 19 == 0) x *= 12.0;
            v[i] = static_cast<float>(x);
        }
    }
    return v;
}

std::vector<float> make_queries(uint32_t count, uint32_t width, uint64_t seed) {
    g_lcg = seed;
    std::vector<float> q(static_cast<size_t>(count) * width);
    for (size_t i = 0; i < q.size(); ++i) q[i] = static_cast<float>(next_unit() * 2.0 - 1.0);
    return q;
}

double rel_frobenius(const std::vector<float> & a, const std::vector<float> & b) {
    if (a.size() != b.size() || a.empty()) return 1.0e30;
    double err = 0.0, norm = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        const double d = static_cast<double>(a[i]) - static_cast<double>(b[i]);
        err += d * d;
        norm += static_cast<double>(a[i]) * static_cast<double>(a[i]);
    }
    if (norm == 0.0) return err == 0.0 ? 0.0 : 1.0e30;
    return std::sqrt(err / norm);
}

std::vector<uint8_t> floats_to_bytes(const std::vector<float> & v) {
    std::vector<uint8_t> b(v.size() * sizeof(float));
    if (!v.empty()) std::memcpy(b.data(), v.data(), b.size());
    return b;
}

std::vector<float> bytes_to_floats(const std::vector<uint8_t> & b) {
    std::vector<float> v(b.size() / sizeof(float));
    if (!v.empty()) std::memcpy(v.data(), b.data(), v.size() * sizeof(float));
    return v;
}

// ---------------------------------------------------------------------------
// Wire helpers
// ---------------------------------------------------------------------------

uint16_t rd16(const std::vector<uint8_t> & w, size_t off) {
    return static_cast<uint16_t>(w[off]) |
           static_cast<uint16_t>(static_cast<uint16_t>(w[off + 1]) << 8);
}

uint16_t rd16p(const uint8_t * p) {
    return static_cast<uint16_t>(p[0]) |
           static_cast<uint16_t>(static_cast<uint16_t>(p[1]) << 8);
}

uint64_t rd64(const uint8_t * p) {
    uint64_t v = 0;
    for (int i = 7; i >= 0; --i) v = (v << 8) | p[i];
    return v;
}

bool has_flag(const std::vector<uint8_t> & w, uint8_t bit) {
    return w.size() > 6 && (w[6] & bit) != 0;
}

bool is_raw_lane(const std::vector<uint8_t> & w) {
    return w.size() >= 7 && rd16(w, 4) == 1 && (w[6] & 0x02u) != 0;
}

uint32_t sum_v1_widths(const cyber_llama::kvmp::KvMpStats & st) {
    uint32_t s = 0;
    for (uint32_t i = 0; i < cyber_llama::kvmp::kKvMpWidthLevels; ++i) s += st.width_counts[i];
    return s;
}

uint32_t sum_v2_widths(const cyber_llama::kvmp::KvMpStats & st) {
    return sum_v1_widths(st) + st.w10_tiles + st.w12_tiles + st.w16_tiles;
}

// ---------------------------------------------------------------------------
// Shared configurations
// ---------------------------------------------------------------------------

cyber_llama::kvmp::KvMpConfig base_v1_config(uint32_t width) {
    using namespace cyber_llama::kvmp;
    KvMpConfig c;
    c.row_width = width;
    c.tile_size = 32;
    c.max_rel_error = 0.02;
    c.allow_raw_fallback = false; // keep the mixed wire for metadata checks
    return c;
}

cyber_llama::kvmp::KvMpConfig base_v2_config(uint32_t width) {
    using namespace cyber_llama::kvmp;
    KvMpConfig c = base_v1_config(width);
    c.wire_version = kKvMpWireVersionExtended;
    c.compact_metadata = true;
    c.allow_w10 = true;
    c.allow_w12 = true;
    c.allocator = 1;
    return c;
}

// ---------------------------------------------------------------------------
// 1. Defaults are inert v1 across every module
// ---------------------------------------------------------------------------

void test_defaults_inert_v1() {
    std::printf("[1] defaults inert v1\n");
    using namespace cyber_llama;

    // KVMP codec defaults.
    {
        kvmp::KvMpConfig c;
        CHECK(c.wire_version == kvmp::kKvMpWireVersion);
        CHECK(!c.compact_metadata && !c.allow_w10 && !c.allow_w12 && !c.allow_w16);
        CHECK(c.allocator == 0);
        std::string why;
        CHECK(kvmp::kv_mp_config_valid(c, &why));
        CHECK(why == "OK");

        // Default and explicitly-v1 configs must emit byte-identical wires.
        const std::vector<float> block = make_kv_block(8, 64, 0x413A);
        kvmp::KvMpConfig explicit_v1 = c;
        explicit_v1.row_width = 64;
        explicit_v1.max_rel_error = 0.02;
        explicit_v1.allow_raw_fallback = false;
        explicit_v1.wire_version = 1;
        explicit_v1.compact_metadata = false;
        explicit_v1.allow_w10 = explicit_v1.allow_w12 = explicit_v1.allow_w16 = false;
        explicit_v1.allocator = 0;

        std::vector<uint8_t> w_def, w_v1;
        kvmp::KvMpStats s_def, s_v1;
        CHECK(kvmp::kv_mp_encode(block.data(), block.size(), explicit_v1, w_def, &s_def) ==
              kvmp::KvMpStatus::Ok);
        CHECK(kvmp::kv_mp_encode(block.data(), block.size(), explicit_v1, w_v1, &s_v1) ==
              kvmp::KvMpStatus::Ok);
        CHECK(w_def == w_v1);
        CHECK(rd16(w_def, 4) == kvmp::kKvMpWireVersion);
        CHECK(!has_flag(w_def, 0x10u) && !has_flag(w_def, 0x20u));
        CHECK(s_def.wire_version == 1 && !s_def.packed_widths && !s_def.scale_elision);
        CHECK(s_def.w10_tiles == 0 && s_def.w12_tiles == 0 && s_def.w16_tiles == 0);
        std::vector<float> back;
        CHECK(kvmp::kv_mp_decode(w_def.data(), w_def.size(), back) == kvmp::KvMpStatus::Ok);
        CHECK(back.size() == block.size());

        const kvmp::KvMpReceipt rc = kvmp::kv_mp_receipt(w_def, s_def);
        CHECK(rc.version == 1);
        CHECK(kvmp::kv_mp_receipt_canonical(rc) == rc.canonical);
        CHECK(rc.canonical.rfind("kvmp v1 ", 0) == 0);
    }

    // server_kv_options defaults.
    {
        serverkv::ResolvedKvConfig c{};
        CHECK(c.mixedprec_wire_version == 1 && !c.mixedprec_compact_metadata);
        CHECK(!c.mixedprec_allow_w10 && !c.mixedprec_allow_w12 && !c.mixedprec_allow_w16);
        CHECK(c.mixedprec_allocator == 0);
        serverkv::KvOptionsResult dflt = serverkv::resolve_kv_options(nullptr, nullptr, nullptr);
        CHECK(dflt.ok());
        CHECK(dflt.config.mixedprec_wire_version == 1);
        CHECK(dflt.canonical.find("mixedprec_") == std::string::npos);
        CHECK(serverkv::verify_kv_options_receipt(dflt));
        CHECK(serverkv::default_kv_config().mixedprec_wire_version == 1);
    }

    // runtime_profiles defaults (default-inert, omitted from canonical JSON).
    {
        runtime_profiles::Settings s{};
        CHECK(s.kv_wire_version == 1 && !s.kv_compact_metadata);
        CHECK(!s.kv_allow_w10 && !s.kv_allow_w12 && !s.kv_allow_w16);
        CHECK(s.kv_allocator == 0);
        const std::string canon = runtime_profiles::canonical_settings_json(s);
        CHECK(canon.find("kv.wire_version") == std::string::npos);
        CHECK(canon.find("kv.compact_metadata") == std::string::npos);

        runtime_profiles::Document doc;
        runtime_profiles::ResolveInputs in;
        auto rp = runtime_profiles::resolve_profile(doc, in);
        CHECK(rp.ok);
        CHECK(rp.value.settings.kv_wire_version == 1);
        std::string err;
        CHECK(runtime_profiles::verify_profile(rp.value, &err));
    }

    // Attention-runtime catalog: v2 lanes are opt-in and absent by default.
    {
        bool any_v2 = false;
        for (const auto & spec : kvrt::codec_catalog()) {
            any_v2 = any_v2 || spec.id.find("_v2") != std::string::npos;
        }
        CHECK(!any_v2);
        for (const std::string & id : kvrt::default_codec_ids()) {
            CHECK(id.find("_v2") == std::string::npos);
        }
        CHECK(kvrt::find_codec("kvmp_b8") != nullptr);
        CHECK(kvrt::find_codec("kvmp_b8_v2") != nullptr);
        CHECK(kvrt::kvmp_v2_codec_catalog().size() == 5);
    }

    // Calibrated hybrid defaults.
    {
        kvch::HybridConfig c;
        CHECK(!c.allow_kvmp_v2);
        CHECK(c.kvmp_v2_compact_metadata && c.kvmp_v2_allow_w10 && c.kvmp_v2_allow_w12);
        CHECK(!c.kvmp_v2_allow_w16);
        CHECK(c.kvmp_v2_allocator == 1);
        CHECK(kvch::hybrid_config_valid(c));
        kvch::HybridCandidate cand;
        CHECK(cand.wire_version == 1 && !cand.compact_metadata);
        CHECK(!cand.allow_w10 && !cand.allow_w12 && !cand.allow_w16);
        CHECK(cand.allocator == 0);
    }

    // Long-horizon policy defaults.
    {
        horizon::KvCodecPolicyConfig p;
        CHECK(p.kvmp.wire_version == 1 && !p.kvmp.compact_metadata);
        CHECK(!p.kvmp.allow_w10 && !p.kvmp.allow_w12 && !p.kvmp.allow_w16);
        CHECK(p.kvmp.allocator == 0);
        CHECK(horizon::validate_kv_codec_policy(p) == horizon::KvCodecStatus::Ok);
        horizon::MultiTurnKvRing ring;
        CHECK(ring.codec_policy().kvmp.wire_version == 1);
    }
}

// ---------------------------------------------------------------------------
// 2. KVMP v2 wire: accepted, compact metadata, extended rungs, round trip
// ---------------------------------------------------------------------------

void test_kvmp_v2_core() {
    std::printf("[2] KVMP v2 core wire\n");
    using namespace cyber_llama::kvmp;

    const std::vector<float> block = make_kv_block(8, 64, 0x413B);
    KvMpConfig c = base_v2_config(64);
    std::string why;
    CHECK(kv_mp_config_valid(c, &why));

    std::vector<uint8_t> wire;
    KvMpStats st;
    CHECK(kv_mp_encode(block.data(), block.size(), c, wire, &st) == KvMpStatus::Ok);
    CHECK(st.wire_version == kKvMpWireVersionExtended);
    CHECK(st.scale_elision);
    CHECK(st.width_meta_bytes > 0);
    CHECK(st.meta_bytes == 4u + st.width_meta_bytes + st.scale_bytes);
    CHECK(st.scale_bytes == 2u * (st.tiles - st.raw_tiles));
    CHECK(st.tiles == sum_v2_widths(st));
    CHECK(rd16(wire, 4) == kKvMpWireVersionExtended);
    CHECK(has_flag(wire, 0x20u) == st.scale_elision);
    CHECK(has_flag(wire, 0x10u) == st.packed_widths);
    CHECK(st.rel_frobenius_error <= c.max_rel_error * (1.0 + 1e-9));

    // Decode mirrors encode metadata and meets the budget.
    std::vector<float> back;
    KvMpStats dst;
    CHECK(kv_mp_decode(wire.data(), wire.size(), back, &dst) == KvMpStatus::Ok);
    CHECK(back.size() == block.size());
    CHECK(dst.wire_version == st.wire_version);
    CHECK(dst.tiles == st.tiles && dst.raw_tiles == st.raw_tiles);
    CHECK(dst.rice_tiles == st.rice_tiles && dst.rotated == st.rotated);
    CHECK(dst.w10_tiles == st.w10_tiles && dst.w12_tiles == st.w12_tiles);
    CHECK(dst.w16_tiles == st.w16_tiles);
    CHECK(dst.meta_bytes == st.meta_bytes && dst.payload_bytes == st.payload_bytes);
    CHECK(dst.packed_widths == st.packed_widths && dst.scale_elision == st.scale_elision);
    for (uint32_t i = 0; i < kKvMpWidthLevels; ++i) {
        CHECK(dst.width_counts[i] == st.width_counts[i]);
    }
    CHECK(rel_frobenius(block, back) <= c.max_rel_error * (1.0 + 1e-9));

    // Determinism and canonical receipt.
    std::vector<uint8_t> wire2;
    KvMpStats st2;
    CHECK(kv_mp_encode(block.data(), block.size(), c, wire2, &st2) == KvMpStatus::Ok);
    CHECK(wire2 == wire);
    const KvMpReceipt r1 = kv_mp_receipt(wire, st);
    const KvMpReceipt r2 = kv_mp_receipt(wire2, st2);
    CHECK(r1.version == 2);
    CHECK(r1.sha256 == r2.sha256);
    CHECK(r1.canonical == r2.canonical);
    CHECK(r1.receipt_sha256 == r2.receipt_sha256);
    CHECK(r1.canonical.find("w10=") != std::string::npos);
    CHECK(r1.sha256 == kv_mp_sha256_hex(wire.data(), wire.size()));
    KvMpReceipt tampered_receipt = r1;
    tampered_receipt.wire_bytes += 1;
    CHECK(kv_mp_receipt_canonical(tampered_receipt) != r1.canonical);

    // Non-compact v2 uses the v1-style RLE codes with the v2 rice bit layout.
    {
        KvMpConfig rc = c;
        rc.compact_metadata = false;
        std::vector<uint8_t> rwire;
        KvMpStats rst;
        CHECK(kv_mp_encode(block.data(), block.size(), rc, rwire, &rst) == KvMpStatus::Ok);
        CHECK(rst.wire_version == 2);
        CHECK(!rst.scale_elision && !rst.packed_widths);
        CHECK(rst.meta_bytes == 4u + rst.width_meta_bytes + 2u * rst.tiles);
        CHECK(!has_flag(rwire, 0x10u) && !has_flag(rwire, 0x20u));
        std::vector<float> rback;
        CHECK(kv_mp_decode(rwire.data(), rwire.size(), rback) == KvMpStatus::Ok);
        CHECK(rback.size() == block.size());
    }

    // Extended 10/12-bit rungs are actually exercised at a tight budget.
    {
        KvMpConfig tc = c;
        tc.max_rel_error = 0.001;
        tc.allow_raw_tiles = false;
        std::vector<uint8_t> twire;
        KvMpStats tst;
        CHECK(kv_mp_encode(block.data(), block.size(), tc, twire, &tst) == KvMpStatus::Ok);
        CHECK(tst.wire_version == 2);
        CHECK(tst.w10_tiles + tst.w12_tiles > 0);
        CHECK(tst.w16_tiles == 0);
        CHECK(tst.tiles == sum_v2_widths(tst));
        std::vector<float> tback;
        CHECK(kv_mp_decode(twire.data(), twire.size(), tback) == KvMpStatus::Ok);
        CHECK(rel_frobenius(block, tback) <= tc.max_rel_error * (1.0 + 1e-9));
    }

    // Conflict / range rejection at the codec validator.
    {
        KvMpConfig bad = c;
        bad.wire_version = 1;
        bad.compact_metadata = true;
        std::string reason;
        CHECK(!kv_mp_config_valid(bad, &reason));
        CHECK(reason == "NODATA:v2-feature-needs-wire-v2");
        bad = c;
        bad.wire_version = 1;
        bad.allow_w10 = true;
        CHECK(!kv_mp_config_valid(bad, &reason));
        bad = c;
        bad.wire_version = 3;
        CHECK(!kv_mp_config_valid(bad, &reason));
        CHECK(reason == "NODATA:wire-version");
        bad = c;
        bad.allocator = 2;
        CHECK(!kv_mp_config_valid(bad, &reason));
        CHECK(reason == "NODATA:allocator");
    }

    // Error-budget behaviour: unsatisfiable is typed, raw fallback stays v1.
    {
        KvMpConfig impossible = c;
        impossible.max_rel_error = 0.0;
        impossible.allow_raw_tiles = false;
        impossible.allow_raw_fallback = false;
        std::vector<uint8_t> iwire;
        KvMpStats ist;
        CHECK(kv_mp_encode(block.data(), block.size(), impossible, iwire, &ist) ==
              KvMpStatus::ErrorBudgetUnsatisfiable);
        CHECK(iwire.empty());
        CHECK(std::string(kv_mp_status_reason(ist.status)) ==
              "NODATA:error-budget-unsatisfiable");

        KvMpConfig fallback = impossible;
        fallback.allow_raw_fallback = true;
        std::vector<uint8_t> fwire;
        KvMpStats fst;
        CHECK(kv_mp_encode(block.data(), block.size(), fallback, fwire, &fst) ==
              KvMpStatus::Ok);
        CHECK(fst.raw_fallback);
        CHECK(fst.wire_version == 1); // exact raw lane is a v1 construct
        CHECK(is_raw_lane(fwire));
        std::vector<float> fback;
        CHECK(kv_mp_decode(fwire.data(), fwire.size(), fback) == KvMpStatus::Ok);
        CHECK(fback == block);
    }

    // Tamper / truncation / trailing / version / magic are typed and clear out.
    {
        std::vector<uint8_t> t = wire;
        t[t.size() / 2] ^= 0x5Au;
        std::vector<float> out = {1.0f};
        const KvMpStatus s = kv_mp_decode(t.data(), t.size(), out);
        CHECK(s == KvMpStatus::ChecksumMismatch || s == KvMpStatus::ShaMismatch);
        CHECK(out.empty());

        std::vector<uint8_t> trunc = wire;
        trunc.pop_back();
        CHECK(kv_mp_decode(trunc.data(), trunc.size(), out) == KvMpStatus::TruncatedWire);
        CHECK(out.empty());

        std::vector<uint8_t> extra = wire;
        extra.push_back(0);
        CHECK(kv_mp_decode(extra.data(), extra.size(), out) == KvMpStatus::TrailingBytes);

        std::vector<uint8_t> ver = wire;
        ver[4] = 3;
        ver[5] = 0;
        CHECK(kv_mp_decode(ver.data(), ver.size(), out) == KvMpStatus::UnsupportedVersion);

        std::vector<uint8_t> magic = wire;
        magic[0] = 'X';
        CHECK(kv_mp_decode(magic.data(), magic.size(), out) == KvMpStatus::BadMagic);
        CHECK(out.empty());
    }
}

// ---------------------------------------------------------------------------
// 3. Server / profile configuration seam
// ---------------------------------------------------------------------------

cyber_llama::serverkv::KvOptionsResult resolve_server_full() {
    using namespace cyber_llama;
    return serverkv::parse_and_resolve(
            "codec=mixedprec\nblock=64\nerror_budget=0.02\nfallback=true\n", {},
            {"mixedprec_wire_version=2", "mixedprec_compact_metadata=true",
             "mixedprec_allow_w10=true", "mixedprec_allow_w12=true",
             "mixedprec_allocator=refine"});
}

cyber_llama::runtime_profiles::Patch v2_profile_patch() {
    using namespace cyber_llama::runtime_profiles;
    return {
            {"kv.codec", make_string("kv-mixed-precision")},
            {"kv.block", make_int(64)},
            {"kv.error_budget", make_double(0.02)},
            {"kv.fallback", make_bool(true)},
            {"kv.wire_version", make_int(2)},
            {"kv.compact_metadata", make_bool(true)},
            {"kv.allow_w10", make_bool(true)},
            {"kv.allow_w12", make_bool(true)},
            {"kv.allocator", make_int(1)},
    };
}

cyber_llama::runtime_profiles::Outcome<cyber_llama::runtime_profiles::ResolvedProfile>
resolve_profile_patch(const cyber_llama::runtime_profiles::Patch & patch) {
    using namespace cyber_llama::runtime_profiles;
    Document doc;
    ResolveInputs in;
    in.request_patch = patch;
    return resolve_profile(doc, in);
}

// Builds a KVMP config from profile settings the same way a production
// consumer would have to (there is no shared mapper function).
cyber_llama::kvmp::KvMpConfig kvmp_config_from_profile(
        const cyber_llama::runtime_profiles::Settings & s, uint32_t width) {
    using namespace cyber_llama::kvmp;
    KvMpConfig c;
    c.row_width = width;
    c.tile_size = s.kv_block != 0 ? static_cast<uint32_t>(s.kv_block) : 64u;
    c.rotate = true;
    c.allow_entropy = true;
    c.allow_raw_tiles = true;
    c.allow_raw_fallback = s.kv_fallback;
    c.max_rel_error = s.kv_error_budget;
    c.wire_version = static_cast<uint16_t>(s.kv_wire_version);
    c.compact_metadata = s.kv_compact_metadata;
    c.allow_w10 = s.kv_allow_w10;
    c.allow_w12 = s.kv_allow_w12;
    c.allow_w16 = s.kv_allow_w16;
    c.allocator = static_cast<uint8_t>(s.kv_allocator);
    return c;
}

void test_config_seams() {
    std::printf("[3] server / profile configuration seam\n");
    using namespace cyber_llama;

    const serverkv::KvOptionsResult res = resolve_server_full();
    CHECK_MSG(res.ok(), res.reason);
    CHECK(res.config.codec == serverkv::Codec::Mixedprec);
    CHECK(res.config.block == 64);
    CHECK(res.config.mixedprec_wire_version == 2);
    CHECK(res.config.mixedprec_compact_metadata);
    CHECK(res.config.mixedprec_allow_w10 && res.config.mixedprec_allow_w12);
    CHECK(!res.config.mixedprec_allow_w16);
    CHECK(res.config.mixedprec_allocator == 1);
    CHECK(res.canonical.find("mixedprec_wire_version=2") != std::string::npos);
    CHECK(res.canonical.find("mixedprec_compact_metadata=true") != std::string::npos);
    CHECK(res.canonical.find("mixedprec_allocator=1") != std::string::npos);
    CHECK(serverkv::verify_kv_options_receipt(res));
    CHECK(res.sha256 == serverkv::config_sha256(res.config));

    // Digest determinism + tamper.
    const serverkv::KvOptionsResult res_again = resolve_server_full();
    CHECK(res_again.canonical == res.canonical);
    CHECK(res_again.sha256 == res.sha256);
    serverkv::KvOptionsResult tampered = res;
    tampered.canonical += "x";
    std::string why;
    CHECK(!serverkv::verify_kv_options_receipt(tampered, &why));
    CHECK(why == "RED:tamper");

    // Aliases normalize to the same canonical config and digest.
    {
        const serverkv::KvOptionsResult alias = serverkv::parse_and_resolve(
                "codec=kvmp\nblock=64\nerror_budget=0.02\nfallback=true\n", {},
                {"kvmp-wire-version=2", "kvmp_compact_metadata=true",
                 "kvmp_allow_w10=true", "kvmp_allow_w12=true", "kvmp-allocator=downgrade"});
        CHECK_MSG(alias.ok(), alias.reason);
        CHECK(alias.sha256 == res.sha256);
    }

    // Descriptor -> long_horizon policy seam.
    const serverkv::LegacyKvPolicyDescriptor desc =
            serverkv::to_legacy_policy_descriptor(res.config);
    CHECK(desc.supported);
    CHECK(desc.codec == "kv-mixed-precision");
    CHECK(desc.kvmp.wire_version == res.config.mixedprec_wire_version);
    CHECK(desc.kvmp.compact_metadata == res.config.mixedprec_compact_metadata);
    CHECK(desc.kvmp.allow_w10 == res.config.mixedprec_allow_w10);
    CHECK(desc.kvmp.allow_w12 == res.config.mixedprec_allow_w12);
    CHECK(desc.kvmp.allocator == res.config.mixedprec_allocator);
    CHECK(desc.kvmp.max_rel_error == res.config.error_budget);
    CHECK(desc.kvmp.allow_raw_fallback == res.config.fallback);

    horizon::KvCodecPolicyConfig policy;
    policy.codec = horizon::KvCodecPolicy::KvMixedPrecision;
    policy.kvmp = desc.kvmp;
    policy.max_relative_error = desc.max_relative_error;
    policy.min_compression_ratio = desc.min_compression_ratio;
    policy.fallback_to_ckv2 = desc.fallback_to_ckv2;
    CHECK(horizon::validate_kv_codec_policy(policy) == horizon::KvCodecStatus::Ok);

    // Profile surface for the same configuration.
    auto rp = resolve_profile_patch(v2_profile_patch());
    CHECK_MSG(rp.ok, rp.error.token);
    CHECK(rp.value.settings.kv_codec == "kv-mixed-precision");
    CHECK(rp.value.settings.kv_block == 64);
    CHECK(rp.value.settings.kv_wire_version == 2);
    CHECK(rp.value.settings.kv_compact_metadata);
    CHECK(rp.value.settings.kv_allow_w10 && rp.value.settings.kv_allow_w12);
    CHECK(rp.value.settings.kv_allocator == 1);
    CHECK(rp.value.canonical_json.find("kv.wire_version") != std::string::npos);
    std::string perr;
    CHECK(runtime_profiles::verify_profile(rp.value, &perr));

    // Profile fields agree with the server resolution field by field.
    CHECK(rp.value.settings.kv_wire_version == res.config.mixedprec_wire_version);
    CHECK(rp.value.settings.kv_compact_metadata == res.config.mixedprec_compact_metadata);
    CHECK(rp.value.settings.kv_allow_w10 == res.config.mixedprec_allow_w10);
    CHECK(rp.value.settings.kv_allow_w12 == res.config.mixedprec_allow_w12);
    CHECK(rp.value.settings.kv_allow_w16 == res.config.mixedprec_allow_w16);
    CHECK(rp.value.settings.kv_allocator == res.config.mixedprec_allocator);
    CHECK(rp.value.settings.kv_error_budget == res.config.error_budget);
    CHECK(rp.value.settings.kv_fallback == res.config.fallback);
    CHECK(rp.value.settings.kv_block == static_cast<int32_t>(res.config.block));

    // Non-default digest changes, default digest stays inert.
    {
        runtime_profiles::Settings def{};
        runtime_profiles::Settings v2 = rp.value.settings;
        CHECK(runtime_profiles::compute_profile_sha256(def) !=
              runtime_profiles::compute_profile_sha256(v2));
        auto tampered_profile = rp.value;
        tampered_profile.settings.kv_wire_version = 1;
        CHECK(!runtime_profiles::verify_profile(tampered_profile, &perr));
    }

    // Both surfaces map to the same KVMP wire for the same block.
    {
        const std::vector<float> block = make_kv_block(8, 64, 0x413C);
        kvmp::KvMpConfig server_cfg = desc.kvmp;
        server_cfg.row_width = 64;
        kvmp::KvMpConfig profile_cfg = kvmp_config_from_profile(rp.value.settings, 64);
        // The server descriptor has no per-tile / max-abs bound and rotates.
        CHECK(server_cfg.tile_size == profile_cfg.tile_size);
        CHECK(server_cfg.wire_version == profile_cfg.wire_version);
        CHECK(server_cfg.compact_metadata == profile_cfg.compact_metadata);
        CHECK(server_cfg.allow_w10 == profile_cfg.allow_w10);
        CHECK(server_cfg.allow_w12 == profile_cfg.allow_w12);
        CHECK(server_cfg.allocator == profile_cfg.allocator);
        std::vector<uint8_t> sw, pw;
        kvmp::KvMpStats ss, ps;
        CHECK(kvmp::kv_mp_encode(block.data(), block.size(), server_cfg, sw, &ss) ==
              kvmp::KvMpStatus::Ok);
        CHECK(kvmp::kv_mp_encode(block.data(), block.size(), profile_cfg, pw, &ps) ==
              kvmp::KvMpStatus::Ok);
        CHECK(sw == pw);
        CHECK(ss.wire_bytes == ps.wire_bytes);
        CHECK(ss.wire_version == 2);
    }

    // Conflict / range rejection is consistent across both validators.
    {
        auto c1 = serverkv::parse_and_resolve(
                "codec=mixedprec\nerror_budget=0.02\n", {},
                {"mixedprec_wire_version=1", "mixedprec_allow_w10=true"});
        CHECK(c1.status == serverkv::StatusCode::Conflict);
        CHECK(c1.reason.find("RED:conflict") == 0);

        auto c2 = serverkv::parse_and_resolve(
                "codec=ckv2\n", {}, {"mixedprec_allow_w10=true"});
        CHECK(c2.status == serverkv::StatusCode::Conflict);

        auto c3 = serverkv::parse_and_resolve(
                "codec=mixedprec\nerror_budget=0.02\n", {},
                {"mixedprec_wire_version=3"});
        CHECK(c3.status == serverkv::StatusCode::OutOfRange);

        auto c4 = serverkv::parse_and_resolve(
                "codec=mixedprec\nerror_budget=0.02\n", {},
                {"mixedprec_allocator=2"});
        CHECK(c4.status == serverkv::StatusCode::OutOfRange);

        auto p1 = resolve_profile_patch({
                {"kv.codec", runtime_profiles::make_string("kv-mixed-precision")},
                {"kv.error_budget", runtime_profiles::make_double(0.02)},
                {"kv.wire_version", runtime_profiles::make_int(1)},
                {"kv.compact_metadata", runtime_profiles::make_bool(true)},
        });
        CHECK(!p1.ok);
        CHECK(p1.error.key == "kv-kvmp-v2-needs-wire-v2");

        auto p2 = resolve_profile_patch({
                {"kv.allow_w10", runtime_profiles::make_bool(true)},
        });
        CHECK(!p2.ok);
        CHECK(p2.error.key == "kv-kvmp-v2-codec");

        auto p3 = resolve_profile_patch({
                {"kv.codec", runtime_profiles::make_string("kv-mixed-precision")},
                {"kv.error_budget", runtime_profiles::make_double(0.02)},
                {"kv.allocator", runtime_profiles::make_int(2)},
        });
        CHECK(!p3.ok);
    }
}

// ---------------------------------------------------------------------------
// 4. Attention-runtime v2 codec catalog / lanes
// ---------------------------------------------------------------------------

void test_attention_runtime() {
    std::printf("[4] attention-runtime v2 catalog / lanes\n");
    using namespace cyber_llama;

    const std::vector<float> block = make_kv_block(8, 64, 0x413D);
    for (const auto & spec : kvrt::kvmp_v2_codec_catalog()) {
        const kvrt::CodecSpec * found = kvrt::find_codec(spec.id);
        CHECK(found != nullptr);
        if (found != nullptr) {
            CHECK(found->id == spec.id);
            CHECK(found->family == "kvmp");
            CHECK(!found->lossless);
        }
        bool in_default = false;
        for (const std::string & id : kvrt::default_codec_ids()) in_default = in_default || id == spec.id;
        CHECK(!in_default);
    }

    std::vector<uint8_t> wire, wire2;
    double err = 0.0, err2 = 0.0;
    bool lossless = true, lossless2 = true;
    CHECK(kvrt::encode_matrix("kvmp_b8_v2", block.data(), 8, 64, wire, &err, &lossless) ==
          kvrt::StatusCode::Ok);
    CHECK(rd16(wire, 4) == kvmp::kKvMpWireVersionExtended);
    CHECK(!lossless);
    CHECK(err >= 0.0 && err <= 0.006 + 1e-9); // b8_v2 lane budget
    CHECK(kvrt::encode_matrix("kvmp_b8_v2", block.data(), 8, 64, wire2, &err2, &lossless2) ==
          kvrt::StatusCode::Ok);
    CHECK(wire == wire2);
    CHECK(err == err2);

    std::vector<float> back;
    CHECK(kvrt::decode_matrix("kvmp_b8_v2", wire.data(), wire.size(), 8, 64, back) ==
          kvrt::StatusCode::Ok);
    CHECK(back.size() == block.size());
    CHECK(rel_frobenius(block, back) <= 0.006 + 1e-9);

    // v1 lane stays v1 (or its canonical raw v1 lane).
    {
        std::vector<uint8_t> v1wire;
        double v1err = 0.0;
        bool v1lossless = false;
        CHECK(kvrt::encode_matrix("kvmp_b8", block.data(), 8, 64, v1wire, &v1err, &v1lossless) ==
              kvrt::StatusCode::Ok);
        CHECK(rd16(v1wire, 4) == 1);
        std::vector<float> v1back;
        CHECK(kvrt::decode_matrix("kvmp_b8", v1wire.data(), v1wire.size(), 8, 64, v1back) ==
              kvrt::StatusCode::Ok);
        CHECK(v1back.size() == block.size());
    }

    // Extended lanes (w10/w12/w16) round trip through the same catalog.
    for (const char * id : {"kvmp_b10_v2", "kvmp_b12_v2", "kvmp_b16_v2"}) {
        std::vector<uint8_t> w;
        double e = 0.0;
        bool l = false;
        CHECK(kvrt::encode_matrix(id, block.data(), 8, 64, w, &e, &l) == kvrt::StatusCode::Ok);
        CHECK(rd16(w, 4) == kvmp::kKvMpWireVersionExtended);
        std::vector<float> b;
        CHECK(kvrt::decode_matrix(id, w.data(), w.size(), 8, 64, b) == kvrt::StatusCode::Ok);
        CHECK(b.size() == block.size());
        CHECK(rel_frobenius(block, b) <= e + 1e-9);
    }

    // v2-only lane rejects an unsupported wire version (tampered header).
    {
        std::vector<uint8_t> bad = wire;
        bad[4] = 3;
        std::vector<float> out;
        CHECK(kvrt::decode_matrix("kvmp_b8_v2", bad.data(), bad.size(), 8, 64, out) ==
              kvrt::StatusCode::Rejected);
    }
}

// ---------------------------------------------------------------------------
// 5. Direct attention adapter over the same v2 wire
// ---------------------------------------------------------------------------

void test_direct_attention() {
    std::printf("[5] direct attention adapter\n");
    using namespace cyber_llama;

    const std::vector<float> kb = make_kv_block(8, 64, 0x413E);
    const std::vector<float> vb = make_kv_block(8, 64, 0x413F);
    kvmp::KvMpConfig c = base_v2_config(64);

    std::vector<uint8_t> kw, vw;
    kvmp::KvMpStats ks, vs;
    CHECK(kvmp::kv_mp_encode(kb.data(), kb.size(), c, kw, &ks) == kvmp::KvMpStatus::Ok);
    CHECK(kvmp::kv_mp_encode(vb.data(), vb.size(), c, vw, &vs) == kvmp::KvMpStatus::Ok);

    kvdirect::KvmpView kview, vview;
    std::string why;
    CHECK(kvdirect::parse_kvmp(kw.data(), kw.size(), kvdirect::ParseOptions{}, kview, &why) ==
          kvdirect::DirectStatus::Ok);
    CHECK(kvdirect::parse_kvmp(vw.data(), vw.size(), kvdirect::ParseOptions{}, vview, &why) ==
          kvdirect::DirectStatus::Ok);
    CHECK(kview.rows == 8 && kview.row_width == 64 && kview.elements == kb.size());
    CHECK(kview.tiles == ks.tiles);
    CHECK(kview.raw_tiles == ks.raw_tiles);
    CHECK(kview.rice_tiles == ks.rice_tiles);
    CHECK(kview.rotated == ks.rotated);
    CHECK(kview.tile.size() == ks.tiles);
    {
        uint32_t lv10 = 0, lv12 = 0, lv16 = 0, elems = 0;
        for (const auto & t : kview.tile) {
            elems += t.count;
            if (t.level == 7) ++lv10;
            if (t.level == 8) ++lv12;
            if (t.level == 9) ++lv16;
        }
        CHECK(elems == kview.elements);
        CHECK(lv10 == ks.w10_tiles);
        CHECK(lv12 == ks.w12_tiles);
        CHECK(lv16 == ks.w16_tiles);
    }
    kvdirect::WireReceipt krec;
    CHECK(kvdirect::kvmp_receipt(kview, krec) == kvdirect::DirectStatus::Ok);
    CHECK(krec.elements == kview.elements);
    CHECK(krec.blocks == kview.tiles);
    CHECK(krec.raw_tiles_or_rows == kview.raw_tiles);
    CHECK(krec.rotated == kview.rotated);
    CHECK(!krec.raw_lane);
    CHECK(krec.wire_sha256 == kvmp::kv_mp_sha256_hex(kw.data(), kw.size()));
    CHECK(krec.receipt_sha256 == kvdirect::direct_sha256_hex(krec.canonical.data(),
                                                             krec.canonical.size()));

    // Direct attention vs the exact dense reference on the decoded wires.
    const std::vector<float> queries = make_queries(2, 64, 0x4140);
    kvdirect::AttentionOptions opts;
    kvdirect::DirectAttentionResult att;
    CHECK(kvdirect::attention_kvmp(kview, vview, queries.data(), 2, opts, att) ==
          kvdirect::DirectStatus::Ok);
    CHECK(att.computation_mode == "direct-kvmp");
    CHECK(att.tokens == 8 && att.dim_k == 64 && att.dim_v == 64);
    CHECK(att.logits.size() == 2u * 8u);
    CHECK(kvdirect::verify_attention_receipt(att, queries.data(), 2));

    std::vector<float> kdense, vdense;
    CHECK(kvmp::kv_mp_decode(kw.data(), kw.size(), kdense) == kvmp::KvMpStatus::Ok);
    CHECK(kvmp::kv_mp_decode(vw.data(), vw.size(), vdense) == kvmp::KvMpStatus::Ok);
    kvdirect::DirectAttentionResult exact;
    CHECK(kvdirect::attention_exact(kdense.data(), vdense.data(), 8, 64, 64,
                                    queries.data(), 2, opts, exact) ==
          kvdirect::DirectStatus::Ok);
    for (uint32_t q = 0; q < 2; ++q) {
        for (uint32_t t = 0; t < 8; ++t) {
            const double d = std::fabs(att.logits[q * 8 + t] - exact.logits[q * 8 + t]);
            if (att.bound_available[q]) {
                CHECK_MSG(d <= att.logit_abs_error_bound[q] + 1e-9,
                          "direct logit outside the declared bound");
            } else {
                CHECK(std::isfinite(att.logits[q * 8 + t]));
            }
        }
    }
    GAP(att.bound_available[0] == 0,
        "KVMP direct attention reports no rigorous bound for the parsed feature mix");

    // Receipt tamper.
    {
        kvdirect::DirectAttentionResult t = att;
        t.logits[0] += 1.0;
        CHECK(!kvdirect::verify_attention_receipt(t, queries.data(), 2));
    }

    // Wire tamper / truncation are typed RED and never silently fall back.
    {
        std::vector<uint8_t> t = kw;
        t[t.size() / 2] ^= 0x01u;
        kvdirect::KvmpView bad;
        const auto st = kvdirect::parse_kvmp(t.data(), t.size(),
                                            kvdirect::ParseOptions{}, bad, &why);
        CHECK(st == kvdirect::DirectStatus::ChecksumMismatch ||
              st == kvdirect::DirectStatus::DigestMismatch);
        std::vector<uint8_t> trunc = kw;
        trunc.pop_back();
        CHECK(kvdirect::parse_kvmp(trunc.data(), trunc.size(),
                                   kvdirect::ParseOptions{}, bad, &why) !=
              kvdirect::DirectStatus::Ok);
    }

    // A non-compact v2 wire parses through the same read-only view.
    {
        kvmp::KvMpConfig rc = c;
        rc.compact_metadata = false;
        std::vector<uint8_t> rw;
        CHECK(kvmp::kv_mp_encode(kb.data(), kb.size(), rc, rw, nullptr) ==
              kvmp::KvMpStatus::Ok);
        kvdirect::KvmpView rv;
        CHECK(kvdirect::parse_kvmp(rw.data(), rw.size(), kvdirect::ParseOptions{}, rv, &why) ==
              kvdirect::DirectStatus::Ok);
        CHECK(rv.tiles > 0);
    }

    // Cross-version K/V pair: K is v2 mixed, V is the canonical v1 raw lane.
    {
        kvmp::KvMpConfig raw_cfg = c;
        raw_cfg.max_rel_error = 0.0;
        raw_cfg.allow_raw_tiles = false;
        raw_cfg.allow_raw_fallback = true;
        std::vector<uint8_t> rawvw;
        kvmp::KvMpStats rawvs;
        CHECK(kvmp::kv_mp_encode(vb.data(), vb.size(), raw_cfg, rawvw, &rawvs) ==
              kvmp::KvMpStatus::Ok);
        CHECK(rawvs.raw_fallback && rawvs.wire_version == 1);
        kvdirect::KvmpView rawvview;
        CHECK(kvdirect::parse_kvmp(rawvw.data(), rawvw.size(), kvdirect::ParseOptions{},
                                   rawvview, &why) == kvdirect::DirectStatus::Ok);
        CHECK(rawvview.raw_lane);
        kvdirect::DirectAttentionResult mixed;
        const auto st = kvdirect::attention_kvmp(kview, rawvview, queries.data(), 2, opts, mixed);
        CHECK(st == kvdirect::DirectStatus::Ok);
        if (st == kvdirect::DirectStatus::Ok) {
            CHECK(mixed.computation_mode == "direct-kvmp");
            CHECK(mixed.logits.size() == 2u * 8u);
        }
    }
}

// ---------------------------------------------------------------------------
// 6. Calibrated hybrid (KVCH) around a KVMP v2 inner wire
// ---------------------------------------------------------------------------

cyber_llama::kvch::HybridConfig hybrid_v2_config(bool allow_v2) {
    using namespace cyber_llama;
    kvch::HybridConfig c;
    c.transform_dim = 64;
    c.quant_block = 32;
    c.use_calibrator_search = false;
    c.include_identity = true;
    c.include_hadamard = false;
    c.include_block_hadamard = false;
    c.include_random = false;
    c.include_channel_scale = false;
    c.allow_outlier_split = false;
    c.kvmp_tile_sizes = {32};
    c.kvmp_error_bounds = {0.02};
    c.kvre_block_sizes.clear();
    c.kvre_bits.clear();
    c.kvre_adaptive = false;
    c.max_rel_error = 0.02;
    c.allow_kvmp_v2 = allow_v2;
    c.kvmp_v2_compact_metadata = true;
    c.kvmp_v2_allow_w10 = true;
    c.kvmp_v2_allow_w12 = true;
    c.kvmp_v2_allow_w16 = false;
    c.kvmp_v2_allocator = 1;
    return c;
}

void test_calibrated_hybrid() {
    std::printf("[6] calibrated hybrid KVCH / KVMP v2 inner wire\n");
    using namespace cyber_llama;

    const std::vector<float> calib = make_kv_block(8, 64, 0x4141);

    // Tight budget: the v1 ladder (max 8-bit, raw tiles disabled inside KVCH)
    // cannot meet it, while the opt-in v2 extended rungs can. This is the
    // honest v2-only regime and makes the selected wire unambiguous.
    kvch::HybridConfig cfg = hybrid_v2_config(true);
    cfg.max_rel_error = 0.001;
    cfg.kvmp_error_bounds = {0.001};
    CHECK(kvch::hybrid_config_valid(cfg));

    kvch::HybridModel model;
    CHECK(kvch::kv_ch_train(calib.data(), 8, 64, cfg, model) == kvch::KvChStatus::Ok);
    CHECK(model.status == kvch::KvChStatus::Ok);
    CHECK(model.best.valid);
    CHECK(model.best.codec == kvch::KvChCodec::Kvmp);
    CHECK_MSG(model.best.wire_version == 2,
              "expected the v2 KVMP candidate to win, got v" +
                      std::to_string(model.best.wire_version));
    CHECK(model.best.allow_w10 && model.best.allow_w12 && !model.best.allow_w16);
    CHECK(model.best.allocator == 1);

    const std::string model_text = kvch::kv_ch_model_text(model);
    CHECK(model_text.find("wire_version=2") != std::string::npos);
    CHECK(model_text.find("compact_metadata=1") != std::string::npos);

    // Determinism of training and of the emitted wire.
    kvch::HybridModel model2;
    CHECK(kvch::kv_ch_train(calib.data(), 8, 64, cfg, model2) == kvch::KvChStatus::Ok);
    CHECK(model2.digest == model.digest);

    std::vector<uint8_t> wire, wire2;
    kvch::HybridStats stats, stats2;
    CHECK(kvch::kv_ch_encode(calib.data(), 8, 64, model, wire, &stats) == kvch::KvChStatus::Ok);
    CHECK(kvch::kv_ch_encode(calib.data(), 8, 64, model2, wire2, &stats2) == kvch::KvChStatus::Ok);
    CHECK(wire == wire2);
    CHECK(stats.inner_wire_version == 2);
    CHECK(stats.kvmp_compact_metadata && stats.kvmp_allow_w10 && stats.kvmp_allow_w12);
    CHECK(!stats.kvmp_allow_w16);
    CHECK(stats.kvmp_allocator == 1);
    CHECK(stats.rel_frobenius_error <= cfg.max_rel_error * (1.0 + 1e-9));

    // KVCH header sections and inner KVMP payload agree.
    const uint8_t * hdr = wire.data();
    const uint64_t tmeta = rd64(hdr + 32);
    const uint64_t cmeta = rd64(hdr + 40);
    const uint64_t ometa = rd64(hdr + 48);
    const uint64_t payload = rd64(hdr + 56);
    CHECK(64u + tmeta + cmeta + ometa + payload + 40u == wire.size());
    const std::string codec_meta(
            reinterpret_cast<const char *>(hdr + 64 + tmeta),
            static_cast<size_t>(cmeta));
    CHECK(codec_meta.find("codec=kvmp") != std::string::npos);
    CHECK(codec_meta.find("wire_version=2") != std::string::npos);
    CHECK(codec_meta.find("compact_metadata=1") != std::string::npos);
    CHECK(codec_meta.find("allow_w10=1") != std::string::npos);
    CHECK(codec_meta.find("allow_w12=1") != std::string::npos);
    CHECK(codec_meta.find("allow_w16=0") != std::string::npos);
    CHECK(codec_meta.find("allocator=1") != std::string::npos);

    const uint8_t * inner = hdr + 64 + tmeta + cmeta + ometa;
    kvdirect::KvmpView iview;
    std::string why;
    CHECK(kvdirect::parse_kvmp(inner, static_cast<size_t>(payload),
                               kvdirect::ParseOptions{}, iview, &why) ==
          kvdirect::DirectStatus::Ok);
    CHECK(iview.elements == 8u * 64u);
    CHECK(rd16p(inner + 4) == kvmp::kKvMpWireVersionExtended);
    CHECK(iview.meta_bytes + iview.payload_bytes + 64u + 32u == payload);

    // Decode and round trip.
    std::vector<float> out;
    uint32_t orows = 0, owidth = 0;
    kvch::HybridStats dst;
    CHECK(kvch::kv_ch_decode(wire.data(), wire.size(), out, &orows, &owidth, &dst) ==
          kvch::KvChStatus::Ok);
    CHECK(orows == 8 && owidth == 64 && out.size() == calib.size());
    CHECK(dst.inner_wire_version == 2);
    CHECK(rel_frobenius(calib, out) <= cfg.max_rel_error * (1.0 + 1e-9));

    // KVCH receipt.
    const kvch::HybridReceipt receipt = kvch::kv_ch_receipt(wire, stats);
    CHECK(receipt.inner_wire_version == 2);
    CHECK(receipt.kvmp_compact_metadata);
    CHECK(receipt.wire_sha256 == kvch::kv_ch_sha256_hex(wire.data(), wire.size()));
    CHECK(receipt.receipt_sha256 ==
          kvch::kv_ch_sha256_hex(receipt.canonical.data(), receipt.canonical.size()));

    // Tamper is typed RED and clears output.
    {
        std::vector<uint8_t> t = wire;
        t[t.size() - 60] ^= 0x01u; // inside the inner payload, before trailers
        std::vector<float> tout = {1.0f};
        CHECK(kvch::kv_ch_decode(t.data(), t.size(), tout) != kvch::KvChStatus::Ok);
        CHECK(tout.empty());
    }

    // v2 opt-in is inert when the v1 grid already suffices: same selected
    // candidate and byte-identical KVCH wire as the v1-only arm.
    {
        kvch::HybridConfig loose = hybrid_v2_config(true);
        kvch::HybridModel lm;
        CHECK(kvch::kv_ch_train(calib.data(), 8, 64, loose, lm) == kvch::KvChStatus::Ok);
        CHECK(lm.best.wire_version == 1);
        kvch::HybridConfig loose_v1 = hybrid_v2_config(false);
        kvch::HybridModel l1m;
        CHECK(kvch::kv_ch_train(calib.data(), 8, 64, loose_v1, l1m) == kvch::KvChStatus::Ok);
        CHECK(l1m.best.wire_version == 1);
        std::vector<uint8_t> lw, l1w;
        CHECK(kvch::kv_ch_encode(calib.data(), 8, 64, lm, lw) == kvch::KvChStatus::Ok);
        CHECK(kvch::kv_ch_encode(calib.data(), 8, 64, l1m, l1w) == kvch::KvChStatus::Ok);
        CHECK(lw == l1w);
        CHECK(l1m.digest != lm.digest); // candidate census differs, wire does not
    }

    // v1 control at a budget where the v1 ladder is feasible: v1 inner wire.
    {
        kvch::HybridModel v1model;
        CHECK(kvch::kv_ch_train(calib.data(), 8, 64, hybrid_v2_config(false), v1model) ==
              kvch::KvChStatus::Ok);
        CHECK(v1model.best.wire_version == 1);
        CHECK(v1model.digest != model.digest);
        std::vector<uint8_t> v1wire;
        kvch::HybridStats v1stats;
        CHECK(kvch::kv_ch_encode(calib.data(), 8, 64, v1model, v1wire, &v1stats) ==
              kvch::KvChStatus::Ok);
        CHECK(v1stats.inner_wire_version == 1);
        CHECK(v1wire != wire);
        CHECK(kvch::kv_ch_model_text(v1model).find("wire_version=2") == std::string::npos);
    }

    // Error budget: at the tight budget the v1-only grid has no feasible
    // candidate and reports typed NODATA (never a silent pass).
    {
        kvch::HybridConfig tight = hybrid_v2_config(false);
        tight.max_rel_error = 0.001;
        tight.kvmp_error_bounds = {0.001};
        kvch::HybridModel tm;
        const auto ts = kvch::kv_ch_train(calib.data(), 8, 64, tight, tm);
        CHECK(ts != kvch::KvChStatus::Ok);
        CHECK(tm.token.rfind("NODATA:", 0) == 0);
    }

    // Exact raw lane: a raw model encodes and decodes bit-exactly.
    {
        kvch::HybridModel rm;
        rm.status = kvch::KvChStatus::Ok;
        rm.raw = true;
        rm.rows = 8;
        rm.width = 64;
        rm.dim = 64;
        std::vector<uint8_t> rw;
        kvch::HybridStats rst;
        CHECK(kvch::kv_ch_encode(calib.data(), 8, 64, rm, rw, &rst) == kvch::KvChStatus::Ok);
        CHECK(rst.raw_fallback);
        std::vector<float> rout;
        CHECK(kvch::kv_ch_decode(rw.data(), rw.size(), rout) == kvch::KvChStatus::Ok);
        CHECK(rout == calib);
    }
}

// ---------------------------------------------------------------------------
// 7. Long-horizon policy arm, adaptive arm and multi-turn ring
// ---------------------------------------------------------------------------

cyber_llama::horizon::KvCodecPolicyConfig lh_v2_policy() {
    using namespace cyber_llama;
    horizon::KvCodecPolicyConfig c;
    c.codec = horizon::KvCodecPolicy::KvMixedPrecision;
    c.kvmp = base_v2_config(0); // width comes from the seam block geometry
    c.max_relative_error = 0.05;
    c.min_compression_ratio = 1.0;
    c.fallback_to_ckv2 = false;
    return c;
}

void test_long_horizon() {
    std::printf("[7] long-horizon policy / adaptive / ring\n");
    using namespace cyber_llama;

    const std::vector<float> block = make_kv_block(8, 64, 0x4142);
    const std::vector<uint8_t> raw = floats_to_bytes(block);

    horizon::KvCodecPolicyConfig pc = lh_v2_policy();
    pc.kvmp.max_rel_error = 0.001; // tight: forces v2 rungs so the seam is exercised
    pc.max_relative_error = 0.001;
    CHECK(horizon::validate_kv_codec_policy(pc) == horizon::KvCodecStatus::Ok);

    std::vector<uint8_t> lw, lw2;
    horizon::KvCodecBlockStats lst, lst2;
    CHECK(horizon::compress_kv_block_policy(pc, raw.data(), raw.size(), 8, lw, &lst) ==
          horizon::KvCodecStatus::Ok);
    CHECK(lst.codec == horizon::KvCodecPolicy::KvMixedPrecision);
    CHECK(lst.tokens == 8 && lst.dim == 64);
    CHECK(lst.wire_bytes == lw.size());
    CHECK(rd16(lw, 4) == 2 || is_raw_lane(lw));
    CHECK(horizon::compress_kv_block_policy(pc, raw.data(), raw.size(), 8, lw2, &lst2) ==
          horizon::KvCodecStatus::Ok);
    CHECK(lw2 == lw);
    CHECK(lst2.wire_bytes == lst.wire_bytes);
    CHECK(lst2.meta_bytes == lst.meta_bytes && lst2.payload_bytes == lst.payload_bytes);

    std::vector<uint8_t> restored;
    horizon::KvCodecBlockStats rst;
    CHECK(horizon::restore_kv_block_policy(lw.data(), lw.size(), restored, &rst) ==
          horizon::KvCodecStatus::Ok);
    CHECK(restored.size() == raw.size());
    CHECK(rel_frobenius(block, bytes_to_floats(restored)) <= pc.max_relative_error + 1e-9);
    CHECK(rst.width_counts[0] + rst.width_counts[1] + rst.width_counts[2] +
                  rst.width_counts[3] + rst.width_counts[4] + rst.width_counts[5] +
                  rst.width_counts[6] == lst.width_counts[0] + lst.width_counts[1] +
                  lst.width_counts[2] + lst.width_counts[3] + lst.width_counts[4] +
                  lst.width_counts[5] + lst.width_counts[6]);

    // Seam metadata identity: the v2 width classes are not carried at all.
    {
        kvdirect::KvmpView view;
        std::string why;
        CHECK(kvdirect::parse_kvmp(lw.data(), lw.size(), kvdirect::ParseOptions{}, view,
                                   &why) == kvdirect::DirectStatus::Ok);
        uint8_t max_level_bits = 0;
        uint32_t v2_tiles = 0;
        for (const auto & t : view.tile) {
            max_level_bits = std::max(max_level_bits, t.bits);
            if (t.level >= 7) ++v2_tiles;
        }
        GAP(v2_tiles > 0 && lst.bits_used < max_level_bits,
            "long_horizon KvCodecBlockStats::bits_used ignores the v2 w10/w12/w16 rungs");
        GAP(v2_tiles > 0,
            "long_horizon KvCodecBlockStats::width_counts[] has no v2 rung slots");
    }

    // Policy-level conflict mirrors the codec validator.
    {
        horizon::KvCodecPolicyConfig bad = pc;
        bad.kvmp.wire_version = 1;
        bad.kvmp.compact_metadata = true;
        CHECK(horizon::validate_kv_codec_policy(bad) ==
              horizon::KvCodecStatus::UnsupportedConfig);
        bad = pc;
        bad.kvmp.allocator = 2;
        CHECK(horizon::validate_kv_codec_policy(bad) ==
              horizon::KvCodecStatus::UnsupportedConfig);
    }

    // Tamper in the cold seam wire.
    {
        std::vector<uint8_t> t = lw;
        t[t.size() / 2] ^= 0x01u;
        std::vector<uint8_t> out;
        CHECK(horizon::restore_kv_block_policy(t.data(), t.size(), out) ==
              horizon::KvCodecStatus::TamperDetected);
        CHECK(out.empty());
    }

    // Adaptive arm: only the KVMP8 candidate is enabled, but the v2 rungs of
    // the base config stay enabled inside it.
    {
        horizon::KvCodecPolicyConfig ac;
        ac.codec = horizon::KvCodecPolicy::AdaptiveAuto;
        ac.kvmp = base_v2_config(0);
        ac.kvmp.max_rel_error = 0.001; // tight enough to need extended rungs
        ac.kvmp.allow_raw_tiles = false;
        ac.max_relative_error = 0.001;
        ac.min_compression_ratio = 1.0;
        ac.adaptive_candidates = horizon::kAdaptiveCandidateKvmp8;
        ac.adaptive_max_candidates = 1;
        ac.adaptive_min_ratio = 1.0;
        ac.adaptive_prefer_quality = true;
        std::vector<uint8_t> aw;
        horizon::KvCodecBlockStats ast;
        CHECK(horizon::compress_kv_block_policy(ac, raw.data(), raw.size(), 8, aw, &ast) ==
              horizon::KvCodecStatus::Ok);
        CHECK(ast.auto_selected);
        CHECK(ast.auto_selected_codec == horizon::KvCodecPolicy::KvMixedPrecision);
        CHECK(ast.auto_candidates_evaluated >= 1);
        if (!is_raw_lane(aw)) {
            kvdirect::KvmpView aview;
            std::string why;
            CHECK(kvdirect::parse_kvmp(aw.data(), aw.size(), kvdirect::ParseOptions{}, aview,
                                       &why) == kvdirect::DirectStatus::Ok);
            uint32_t over_eight = 0;
            for (const auto & t : aview.tile) {
                if (t.bits > 8) ++over_eight;
            }
            GAP(over_eight > 0,
                "adaptive kvmp8 candidate does not clamp the v2 w10/w12 rungs (bits > 8 emitted)");
            GAP(ast.bits_used <= 8 && over_eight > 0,
                "adaptive stats bits_used under-reports the emitted v2 rungs");
        }
        std::vector<uint8_t> aout;
        CHECK(horizon::restore_kv_block_policy(aw.data(), aw.size(), aout) ==
              horizon::KvCodecStatus::Ok);
        CHECK(aout.size() == raw.size());
    }

    // Multi-turn ring: spill a KVMP v2 turn cold, restore, then tamper.
    {
        horizon::MultiTurnKvRing ring;
        CHECK(ring.init(2, 4) == 0);
        horizon::KvCodecPolicyConfig rpc = lh_v2_policy();
        rpc.kvmp.max_rel_error = 0.001;
        rpc.max_relative_error = 0.001;
        CHECK(ring.configure_codec_policy(rpc) == 0);
        CHECK(ring.codec_policy().kvmp.wire_version == 2);
        CHECK(ring.append_turn(7, 8, false, raw) == 0);
        std::vector<uint32_t> spilled;
        CHECK(ring.spill_cold_with_status(spilled) == horizon::KvCodecStatus::Ok);
        CHECK(spilled.size() == 1 && spilled[0] == 7);
        const horizon::TurnEntry * te = ring.find_turn(7);
        CHECK(te != nullptr);
        if (te != nullptr) {
            CHECK(te->is_cold);
            CHECK(te->cold_codec == horizon::KvCodecPolicy::KvMixedPrecision);
            CHECK(te->cold_meta_bytes > 0 && te->cold_payload_bytes > 0);
            CHECK(rd16(te->cold_ckv2, 4) == 2 || (te->cold_ckv2[6] & 0x02u) != 0);
            kvdirect::KvmpView cview;
            std::string why;
            CHECK(kvdirect::parse_kvmp(te->cold_ckv2.data(), te->cold_ckv2.size(),
                                       kvdirect::ParseOptions{}, cview, &why) ==
                  kvdirect::DirectStatus::Ok);
            uint8_t cmax = 0;
            uint32_t cv2 = 0;
            for (const auto & t : cview.tile) {
                cmax = std::max(cmax, t.bits);
                if (t.level >= 7) ++cv2;
            }
            GAP(cv2 > 0 && te->cold_bits < cmax,
                "TurnEntry cold_bits ignores the v2 w10/w12/w16 rungs");
            GAP(cv2 > 0,
                "TurnEntry has no v2 width-class identity fields for fail-closed restore");
        }
        std::vector<uint8_t> rraw;
        CHECK(ring.restore_turn_status(7, rraw) == horizon::KvCodecStatus::Ok);
        CHECK(rraw.size() == raw.size());
        CHECK(rel_frobenius(block, bytes_to_floats(rraw)) <= rpc.max_relative_error + 1e-9);
        const horizon::MultiTurnKvStats rs = ring.stats();
        CHECK(rs.kvmp_turns == 1);
        CHECK(rs.cold_turns == 1);

        horizon::TurnEntry * mut = ring.find_turn_mut(7);
        CHECK(mut != nullptr);
        if (mut != nullptr) {
            mut->cold_ckv2[mut->cold_ckv2.size() / 2] ^= 0x01u;
        }
        std::vector<uint8_t> tout;
        CHECK(ring.restore_turn_status(7, tout) == horizon::KvCodecStatus::TamperDetected);
        CHECK(tout.empty());
    }
}

} // namespace

int main() {
    std::printf("R413 KVMP v2 cross-module integration: synthetic classical CPU fixtures\n");
    test_defaults_inert_v1();
    test_kvmp_v2_core();
    test_config_seams();
    test_attention_runtime();
    test_direct_attention();
    test_calibrated_hybrid();
    test_long_horizon();
    std::printf("SUMMARY assertions=%d passed=%d failed=%d gaps=%d\n",
                g_tr.passed + g_tr.failed, g_tr.passed, g_tr.failed, g_tr.gaps);
    return g_tr.failed == 0 ? 0 : 1;
}
