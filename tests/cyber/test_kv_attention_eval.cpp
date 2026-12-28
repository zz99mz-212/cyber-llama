// SPDX-License-Identifier: MIT
// Provenance-Declaration: cyber-llama fork addition (commit 128a487c7, module kv_attention_eval; rights MIT-llama-fork; base LICENSE MIT, NOTICE.cyber.md).
// Origin: standard-engineering (deterministic attention-output evaluation harness over standard metrics).
// Clean-room: authored for cyber-llama from published algorithms, standard mathematics, public specifications and concept-level design notes; no third-party or sibling-repository code copied (NOTICE.cyber.md section 2).
// Provenance note: author declaration observed on disk; not an independent legal attestation.
// R240 tests for the full attention-output KV evaluation harness.
// Synthetic fixtures are labelled SYNTHETIC. The optional captured-KV check is
// labelled OBSERVED only when the bounded KVEX0001 parse succeeds, otherwise it
// asserts the typed NODATA path. Classical CPU only; no quantum claim.

#include "cyber_llama/kv_attention_eval.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

using namespace cyber_llama::kvae;

static int g_failures = 0;

#define CHECK_TRUE(cond)                                                     \
    do {                                                                     \
        if (!(cond)) {                                                       \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__,     \
                         #cond);                                             \
            ++g_failures;                                                    \
        }                                                                    \
    } while (0)

#define CHECK_NEAR(a, b, eps)                                                \
    do {                                                                     \
        const double va = (a);                                               \
        const double vb = (b);                                               \
        const double ve = (eps);                                             \
        if (!(std::fabs(va - vb) <= ve)) {                                    \
            std::fprintf(stderr,                                             \
                         "FAIL %s:%d: |%.17g - %.17g| > %.17g\n", __FILE__,  \
                         __LINE__, va, vb, ve);                              \
            ++g_failures;                                                    \
        }                                                                    \
    } while (0)

namespace {

AttentionInput make_problem(const AttentionShape & shape,
                            std::vector<float> keys,
                            std::vector<float> values,
                            std::vector<float> query,
                            std::vector<uint32_t> positions,
                            double scale) {
    AttentionInput in;
    in.shape = shape;
    in.keys = std::move(keys);
    in.values = std::move(values);
    in.queries = uint32_t(positions.size());
    in.query = std::move(query);
    in.query_positions = std::move(positions);
    in.scale = scale;
    in.causal = true;
    return in;
}

std::vector<uint8_t> make_kvex(uint32_t rows, uint32_t cols,
                              const std::vector<float> & k,
                              const std::vector<float> & v) {
    std::vector<uint8_t> b;
    static const char magic[8] = {'K', 'V', 'E', 'X', '0', '0', '0', '1'};
    b.insert(b.end(), magic, magic + 8);
    auto u32 = [&b](uint32_t x) {
        for (int i = 0; i < 4; ++i) {
            b.push_back(uint8_t((x >> (8 * i)) & 0xffu));
        }
    };
    auto f32 = [&u32](float f) {
        uint32_t x = 0;
        std::memcpy(&x, &f, sizeof(x));
        u32(x);
    };
    u32(1);      // version
    u32(1);      // n_slots
    u32(rows);   // n_cells
    u32(1);      // n_head_kv
    u32(cols);   // head_dim
    u32(0);      // v_trans
    u32(0);      // reserved
    u32(0);      // attn_slot
    u32(rows);   // rows
    u32(cols);   // cols
    for (float x : k) {
        f32(x);
    }
    for (float x : v) {
        f32(x);
    }
    return b;
}

const CodecEvalRow * row_by_id(const AttentionEvalReport & report,
                              const std::string & id) {
    for (const CodecEvalRow & r : report.rows) {
        if (r.codec_id == id) {
            return &r;
        }
    }
    return nullptr;
}

// -----------------------------------------------------------------------------
// Status / metadata
// -----------------------------------------------------------------------------

void test_status_tokens() {
    CHECK_TRUE(std::string(execution_class()) == "classical-cpu-deterministic");
    CHECK_TRUE(std::string(module_version()).rfind("R240", 0) == 0);
    CHECK_TRUE(std::string(scope_note()).find("no-quantum") !=
               std::string::npos);
    CHECK_TRUE(make_ok().token() == "OBSERVED");
    CHECK_TRUE(make_nodata("x").token() == "NODATA:x");
    CHECK_TRUE(make_rejected("y").token() == "RED:y");
    CHECK_TRUE(std::string(status_code_name(StatusCode::NoData)) == "NODATA");
}

// -----------------------------------------------------------------------------
// Hand-checked exact attention
// -----------------------------------------------------------------------------

void test_hand_checked_attention() {
    // One head, 2 tokens, dim 2. q = [1, 0], scale = 1.
    // scores = [1, 0] at position 1 -> softmax([1, 0]).
    AttentionInput in = make_problem(
        AttentionShape{1, 1, 2, 2}, {1.0f, 0.0f, 0.0f, 1.0f},
        {1.0f, 0.0f, 0.0f, 2.0f}, {1.0f, 0.0f}, {1u}, 1.0);
    CHECK_TRUE(resolve_attention_queries(in).ok());
    AttentionTrace tr;
    CHECK_TRUE(compute_attention_trace(in, tr).ok());
    CHECK_TRUE(tr.rows.size() == 1);
    const double e = std::exp(1.0);
    const double p0 = e / (1.0 + e);
    const double p1 = 1.0 / (1.0 + e);
    CHECK_NEAR(tr.rows[0].probabilities[0], p0, 1e-12);
    CHECK_NEAR(tr.rows[0].probabilities[1], p1, 1e-12);
    CHECK_NEAR(tr.rows[0].output[0], p0, 1e-12);
    CHECK_NEAR(tr.rows[0].output[1], 2.0 * p1, 1e-12);
    CHECK_NEAR(tr.rows[0].entropy,
               -(p0 * std::log(p0) + p1 * std::log(p1)), 1e-12);
    CHECK_TRUE(tr.rows[0].visible == 2);

    // Position 0: only token 0 is visible -> p = [1, 0], output = V0.
    AttentionInput in0 = in;
    in0.query_positions = {0u};
    CHECK_TRUE(resolve_attention_queries(in0).ok());
    AttentionTrace tr0;
    CHECK_TRUE(compute_attention_trace(in0, tr0).ok());
    CHECK_NEAR(tr0.rows[0].probabilities[0], 1.0, 1e-15);
    CHECK_NEAR(tr0.rows[0].probabilities[1], 0.0, 1e-15);
    CHECK_NEAR(tr0.rows[0].output[0], 1.0, 1e-15);
    CHECK_NEAR(tr0.rows[0].output[1], 0.0, 1e-15);
    CHECK_TRUE(tr0.rows[0].visible == 1);
}

// -----------------------------------------------------------------------------
// Hand-checked distribution metrics
// -----------------------------------------------------------------------------

void test_hand_checked_divergence() {
    const std::vector<double> p = {0.5, 0.5};
    const std::vector<double> q = {0.75, 0.25};
    DistributionDivergence d;
    CHECK_TRUE(compare_attention_distributions(p, q, 1, d).ok());
    const double kl_expected =
        0.5 * std::log(0.5 / 0.75) + 0.5 * std::log(0.5 / 0.25);
    CHECK_NEAR(d.softmax_kl, kl_expected, 1e-12);
    CHECK_NEAR(d.softmax_tv, 0.25, 1e-12);
    const std::vector<double> m = {0.625, 0.375};
    const double js_expected =
        0.5 * (0.5 * std::log(0.5 / 0.625) + 0.5 * std::log(0.5 / 0.375)) +
        0.5 * (0.75 * std::log(0.75 / 0.625) +
               0.25 * std::log(0.25 / 0.375));
    CHECK_NEAR(d.softmax_js, js_expected, 1e-12);
    CHECK_NEAR(d.topk_overlap, 1.0, 1e-15);
    CHECK_NEAR(d.topk_retention, 1.5, 1e-12);
    const double hp = std::log(2.0);
    const double hq = -(0.75 * std::log(0.75) + 0.25 * std::log(0.25));
    CHECK_NEAR(d.entropy_shift, hq - hp, 1e-12);

    // Tie-break: equal probabilities choose the lower index first.
    const std::vector<double> tie = {0.4, 0.4, 0.2};
    CHECK_TRUE(compare_attention_distributions(tie, tie, 2, d).ok());
    CHECK_NEAR(d.topk_overlap, 1.0, 1e-15);
    CHECK_NEAR(d.topk_retention, 1.0, 1e-12);
    CHECK_NEAR(d.softmax_kl, 0.0, 1e-15);

    // Guards.
    CHECK_TRUE(compare_attention_distributions({1.0, 0.0}, {1.0}, 1, d)
                   .code == StatusCode::Rejected);
    CHECK_TRUE(compare_attention_distributions({1.0, 0.0}, {1.0, 0.0}, 0, d)
                   .code == StatusCode::Rejected);
    CHECK_TRUE(compare_attention_distributions({1.0, -1.0}, {1.0, 0.0}, 1, d)
                   .code == StatusCode::Rejected);
    CHECK_TRUE(compare_attention_distributions({0.0, 0.0}, {1.0, 0.0}, 1, d)
                   .code == StatusCode::Rejected);
}

// -----------------------------------------------------------------------------
// Hand-checked V-weighted output error
// -----------------------------------------------------------------------------

void test_hand_checked_v_output_error() {
    // K rows identical -> p = [0.5, 0.5]. V = I -> output [0.5, 0.5].
    // The probe codec doubles V -> output [1, 1]: relative error 1, cosine 1.
    AttentionInput in = make_problem(
        AttentionShape{1, 1, 2, 2}, {1.0f, 0.0f, 1.0f, 0.0f},
        {1.0f, 0.0f, 0.0f, 1.0f}, {1.0f, 0.0f}, {1u}, 1.0);
    CHECK_TRUE(resolve_attention_queries(in).ok());

    AttentionCodecRegistry reg;
    CHECK_TRUE(reg.add({"identity_fp32", "control", "identity", true, true,
                        codec_identity})
                   .ok());
    CHECK_TRUE(reg.add({"double_v", "probe", "doubles V", false, true,
                        [](const float * k, const float * v, uint32_t t,
                           uint32_t d) {
                            CodecOutput out = codec_identity(k, v, t, d);
                            for (float & x : out.values) {
                                x *= 2.0f;
                            }
                            return out;
                        }})
                   .ok());
    AttentionEvalConfig cfg;
    cfg.top_k = 2;
    cfg.proxy_logits = 2;
    const AttentionEvalReport rep =
        evaluate_attention_fixture(in, reg, cfg);
    CHECK_TRUE(rep.status.ok());
    CHECK_TRUE(rep.control_matched);
    const CodecEvalRow * row = row_by_id(rep, "double_v");
    CHECK_TRUE(row != nullptr);
    if (row != nullptr) {
        CHECK_TRUE(row->status.ok());
        CHECK_TRUE(row->metrics.defined);
        CHECK_NEAR(row->metrics.softmax_kl, 0.0, 1e-15);
        CHECK_NEAR(row->metrics.softmax_tv, 0.0, 1e-15);
        CHECK_NEAR(row->metrics.topk_overlap, 1.0, 1e-15);
        CHECK_NEAR(row->metrics.topk_retention, 1.0, 1e-12);
        CHECK_NEAR(row->metrics.output_relative_error, 1.0, 1e-12);
        CHECK_NEAR(row->metrics.output_cosine, 1.0, 1e-12);
    }
}

// -----------------------------------------------------------------------------
// Codec ordering + Pareto
// -----------------------------------------------------------------------------

void test_codec_ordering_and_pareto() {
    SyntheticAttentionSpec spec;
    spec.pattern = AttentionPattern::Clustered;
    spec.layers = 1;
    spec.heads = 2;
    spec.tokens = 12;
    spec.queries = 3;
    spec.dim = 8;
    const AttentionInput in = make_synthetic_attention_input(spec);
    CHECK_TRUE(validate_attention_input(in).ok());

    const AttentionCodecRegistry reg = make_control_codec_set();
    AttentionEvalConfig cfg;
    cfg.top_k = 3;
    cfg.proxy_logits = 4;
    const AttentionEvalReport rep =
        evaluate_attention_fixture(in, reg, cfg);
    CHECK_TRUE(rep.status.ok());
    CHECK_TRUE(rep.control_matched);
    CHECK_TRUE(rep.fixture_label == "SYNTHETIC");

    const CodecEvalRow * id = row_by_id(rep, "identity_fp32");
    const CodecEvalRow * f16 = row_by_id(rep, "fp16");
    const CodecEvalRow * i8 = row_by_id(rep, "naive_int8");
    const CodecEvalRow * i4 = row_by_id(rep, "naive_int4");
    const CodecEvalRow * vonly = row_by_id(rep, "v_only_int8");
    CHECK_TRUE(id != nullptr && f16 != nullptr && i8 != nullptr &&
               i4 != nullptr && vonly != nullptr);
    if (id != nullptr && f16 != nullptr && i8 != nullptr && i4 != nullptr &&
        vonly != nullptr) {
        CHECK_TRUE(id->status.ok() && f16->status.ok() && i8->status.ok() &&
                   i4->status.ok() && vonly->status.ok());
        CHECK_NEAR(id->metrics.output_relative_error, 0.0, 1e-15);
        CHECK_NEAR(id->metrics.softmax_kl, 0.0, 1e-15);
        CHECK_NEAR(id->metrics.compression_ratio, 1.0, 1e-12);
        CHECK_NEAR(f16->metrics.compression_ratio, 2.0, 1e-12);
        CHECK_TRUE(i8->metrics.compression_ratio > f16->metrics.compression_ratio);
        CHECK_TRUE(i4->metrics.compression_ratio > i8->metrics.compression_ratio);

        // V-only distortion must leave the K-driven attention distribution
        // exactly intact while the V-weighted output moves.
        CHECK_NEAR(vonly->metrics.softmax_kl, 0.0, 1e-15);
        CHECK_NEAR(vonly->metrics.softmax_tv, 0.0, 1e-15);
        CHECK_NEAR(vonly->metrics.topk_overlap, 1.0, 1e-15);
        CHECK_NEAR(vonly->metrics.topk_retention, 1.0, 1e-12);
        CHECK_TRUE(vonly->metrics.output_relative_error > 0.0);
    }

    CHECK_TRUE(!rep.pareto.frontier_ids.empty());
    size_t ok_rows = 0;
    for (const CodecEvalRow & r : rep.rows) {
        if (r.status.ok() && r.metrics.defined) {
            ++ok_rows;
        }
    }
    CHECK_TRUE(rep.pareto.ranking.size() == ok_rows);
    bool saw_rank1 = false;
    for (const ParetoRankEntry & e : rep.pareto.ranking) {
        CHECK_TRUE(e.pareto_rank >= 1);
        CHECK_TRUE(e.error_rank >= 1);
        if (e.pareto_rank == 1) {
            saw_rank1 = true;
            CHECK_TRUE(e.on_frontier);
        }
    }
    CHECK_TRUE(saw_rank1);

    // Direct dominance: A dominates C, B dominates C, D dominates C.
    const std::vector<ParetoPoint> pts = {
        {"A", 0.1, 2.0}, {"B", 0.2, 4.0}, {"C", 0.3, 1.0}, {"D", 0.05, 1.5}};
    const ParetoAnalysis pa = analyze_pareto(pts);
    CHECK_TRUE(pa.frontier_ids.size() == 3);
    if (pa.frontier_ids.size() == 3) {
        CHECK_TRUE(pa.frontier_ids[0] == "D");
        CHECK_TRUE(pa.frontier_ids[1] == "A");
        CHECK_TRUE(pa.frontier_ids[2] == "B");
    }
    uint32_t c_dominated = 0;
    uint32_t c_rank = 0;
    for (const ParetoRankEntry & e : pa.ranking) {
        if (e.id == "C") {
            c_dominated = e.dominated_by;
            c_rank = e.pareto_rank;
        }
    }
    CHECK_TRUE(c_dominated == 3);
    CHECK_TRUE(c_rank == 2);
    CHECK_TRUE(analyze_pareto({}).ranking.empty());
}

// -----------------------------------------------------------------------------
// Determinism, receipt and tamper
// -----------------------------------------------------------------------------

void test_determinism_receipt_tamper() {
    SyntheticAttentionSpec spec;
    spec.layers = 1;
    spec.heads = 1;
    spec.tokens = 8;
    spec.queries = 2;
    spec.dim = 4;
    spec.pattern = AttentionPattern::Outlier;
    const AttentionInput in = make_synthetic_attention_input(spec);
    const AttentionCodecRegistry reg = make_control_codec_set();
    AttentionEvalConfig cfg;
    cfg.top_k = 2;
    cfg.proxy_logits = 3;

    const AttentionEvalReport a = evaluate_attention_fixture(in, reg, cfg);
    const AttentionEvalReport b = evaluate_attention_fixture(in, reg, cfg);
    CHECK_TRUE(a.status.ok());
    CHECK_TRUE(a.receipt_json == b.receipt_json);
    CHECK_TRUE(a.receipt_sha256 == b.receipt_sha256);
    CHECK_TRUE(verify_report_seal(a));

    AttentionEvalReport tampered = a;
    CHECK_TRUE(!tampered.rows.empty());
    if (!tampered.rows.empty()) {
        tampered.rows[0].metrics.softmax_kl += 0.25;
    }
    CHECK_TRUE(!verify_report_seal(tampered));

    AttentionEvalReport tampered2 = a;
    if (!tampered2.receipt_sha256.empty()) {
        tampered2.receipt_sha256[0] =
            tampered2.receipt_sha256[0] == 'a' ? 'b' : 'a';
    }
    CHECK_TRUE(!verify_report_seal(tampered2));

    // Known SHA-256 vectors.
    CHECK_TRUE(sha256_hex(std::string("abc")) ==
               "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f200"
               "15ad");
    CHECK_TRUE(sha256_hex(std::string("")) ==
               "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b785"
               "2b855");

    // JSON escaping is canonical and the seal still verifies.
    AttentionInput quoted = in;
    quoted.data_provenance = "SYNTHETIC:\"q\"\\x";
    const AttentionEvalReport q = evaluate_attention_fixture(quoted, reg, cfg);
    CHECK_TRUE(q.receipt_json.find("\\\"q\\\"") != std::string::npos);
    CHECK_TRUE(verify_report_seal(q));
}

// -----------------------------------------------------------------------------
// Guards and controls
// -----------------------------------------------------------------------------

void test_guards_and_controls() {
    AttentionInput bad;
    CHECK_TRUE(validate_attention_input(bad).code == StatusCode::NoData);
    bad.shape = AttentionShape{1, 1, 2, 2};
    CHECK_TRUE(validate_attention_input(bad).reason == "keys-shape-mismatch");
    bad.keys = {1.0f, 0.0f, 0.0f, 1.0f};
    bad.values = {1.0f, 0.0f, 0.0f, 1.0f};
    bad.keys[0] = std::numeric_limits<float>::quiet_NaN();
    CHECK_TRUE(validate_attention_input(bad).reason == "non-finite-keys");

    SyntheticAttentionSpec spec;
    spec.layers = 1;
    spec.heads = 1;
    spec.tokens = 4;
    spec.queries = 1;
    spec.dim = 4;
    const AttentionInput in = make_synthetic_attention_input(spec);
    const AttentionCodecRegistry reg = make_control_codec_set();

    AttentionEvalConfig bad_k;
    bad_k.top_k = 99;
    const AttentionEvalReport rk = evaluate_attention_fixture(in, reg, bad_k);
    CHECK_TRUE(!rk.status.ok());
    const CodecEvalRow * id = row_by_id(rk, "identity_fp32");
    CHECK_TRUE(id != nullptr && id->status.reason == "invalid-top-k");

    AttentionCodecRegistry no_control;
    CHECK_TRUE(no_control.add({"fp16", "control", "", false, true, codec_fp16})
                   .ok());
    AttentionEvalConfig cfg;
    cfg.top_k = 2;
    const AttentionEvalReport rn =
        evaluate_attention_fixture(in, no_control, cfg);
    CHECK_TRUE(rn.status.code == StatusCode::Rejected);
    CHECK_TRUE(rn.status.reason == "missing-lossless-control");

    AttentionCodecRegistry lossy_control;
    CHECK_TRUE(lossy_control.add({"identity_fp32", "control", "", false, true,
                                  codec_fp16})
                   .ok());
    const AttentionEvalReport rl =
        evaluate_attention_fixture(in, lossy_control, cfg);
    CHECK_TRUE(rl.status.reason == "control-not-lossless");

    AttentionCodecRegistry bad_control;
    CHECK_TRUE(bad_control.add(
                   {"identity_fp32", "control", "", true, true,
                    [](const float * k, const float * v, uint32_t t,
                       uint32_t d) {
                        CodecOutput out = codec_identity(k, v, t, d);
                        for (float & x : out.values) {
                            x = 0.0f;
                        }
                        return out;
                    }})
                   .ok());
    const AttentionEvalReport rb =
        evaluate_attention_fixture(in, bad_control, cfg);
    CHECK_TRUE(rb.status.reason == "control-mismatch");

    AttentionCodecRegistry empty;
    const AttentionEvalReport re = evaluate_attention_fixture(in, empty, cfg);
    CHECK_TRUE(re.status.reason == "missing-lossless-control");

    // A codec that cannot run on this shape must surface its typed reason in
    // its row without poisoning the control.
    SyntheticAttentionSpec odd = spec;
    odd.dim = 3;
    const AttentionInput in_odd = make_synthetic_attention_input(odd);
    AttentionCodecRegistry rot;
    CHECK_TRUE(rot.add({"identity_fp32", "control", "", true, true,
                        codec_identity})
                   .ok());
    CHECK_TRUE(rot.add({"rotate_int8", "rotate", "", false, true,
                        [](const float * k, const float * v, uint32_t t,
                           uint32_t d) {
                            return codec_rotate_quant(k, v, t, d, 8);
                        }})
                   .ok());
    const AttentionEvalReport rr =
        evaluate_attention_fixture(in_odd, rot, cfg);
    const CodecEvalRow * rot_row = row_by_id(rr, "rotate_int8");
    CHECK_TRUE(rot_row != nullptr && !rot_row->status.ok());
    CHECK_TRUE(rot_row != nullptr &&
               rot_row->status.reason == "rotate-requires-power-of-two-dim");
    CHECK_TRUE(rr.control_matched);

    AttentionCodecRegistry zero;
    CHECK_TRUE(zero.add({"identity_fp32", "control", "", true, true,
                         codec_identity})
                   .ok());
    CHECK_TRUE(zero.add({"zero_wire", "probe", "", false, true,
                         [](const float * k, const float * v, uint32_t t,
                            uint32_t d) {
                             CodecOutput out = codec_identity(k, v, t, d);
                             out.encoded_bytes = 0;
                             return out;
                         }})
                   .ok());
    const AttentionEvalReport rz =
        evaluate_attention_fixture(in, zero, cfg);
    const CodecEvalRow * zero_row = row_by_id(rz, "zero_wire");
    CHECK_TRUE(zero_row != nullptr &&
               zero_row->status.reason == "codec-zero-bytes");
}

// -----------------------------------------------------------------------------
// Captured KV reader
// -----------------------------------------------------------------------------

void test_capture_reader() {
    const std::vector<uint8_t> bytes =
        make_kvex(1, 2, {1.0f, 2.0f}, {3.0f, 4.0f});
    CapturedKvResult r = parse_captured_kv(bytes.data(), bytes.size(), "memory");
    CHECK_TRUE(r.status.ok());
    CHECK_TRUE(r.bundle.slots == 1);
    CHECK_TRUE(r.bundle.head_dim == 2);
    CHECK_TRUE(r.bundle.n_head_kv == 1);
    CHECK_TRUE(r.bundle.layers.size() == 1);
    if (!r.bundle.layers.empty()) {
        CHECK_TRUE(r.bundle.layers[0].rows == 1);
        CHECK_TRUE(r.bundle.layers[0].cols == 2);
        CHECK_NEAR(r.bundle.layers[0].keys[1], 2.0, 1e-15);
        CHECK_NEAR(r.bundle.layers[0].values[0], 3.0, 1e-15);
    }

    std::vector<uint8_t> bad_magic = bytes;
    bad_magic[0] = 'X';
    CHECK_TRUE(parse_captured_kv(bad_magic.data(), bad_magic.size(), "m")
                   .status.code == StatusCode::Rejected);

    std::vector<uint8_t> truncated = bytes;
    truncated.pop_back();
    CHECK_TRUE(parse_captured_kv(truncated.data(), truncated.size(), "m")
                   .status.reason == "capture-truncated-layer-data");

    std::vector<uint8_t> trailing = bytes;
    trailing.push_back(0);
    CHECK_TRUE(parse_captured_kv(trailing.data(), trailing.size(), "m")
                   .status.reason == "capture-trailing-bytes");

    std::vector<uint8_t> version = bytes;
    version[8] = 2;
    CHECK_TRUE(parse_captured_kv(version.data(), version.size(), "m")
                   .status.code == StatusCode::NoData);

    std::vector<uint8_t> shape = bytes;
    shape[20] = 0; // n_head_kv = 0
    CHECK_TRUE(parse_captured_kv(shape.data(), shape.size(), "m")
                   .status.reason == "capture-invalid-shape");

    const CapturedKvResult missing = load_captured_kv_file(
        "/tmp/opencode/r240/definitely-missing-kvex.bin");
    CHECK_TRUE(!missing.status.ok());
    CHECK_TRUE(missing.status.token().rfind("NODATA:", 0) == 0);

    // Optional read-only real capture. OBSERVED only if the bounded parse
    // succeeds; otherwise the typed NODATA path is asserted.
    const CapturedKvResult capture =
        load_captured_kv_file(default_capture_path());
    if (capture.status.ok()) {
        CHECK_TRUE(capture.bundle.slots == 6);
        CHECK_TRUE(capture.bundle.n_head_kv == 8);
        CHECK_TRUE(capture.bundle.head_dim == 64);
        for (const CapturedKvSlot & slot : capture.bundle.layers) {
            CHECK_TRUE(slot.rows == 22);
            CHECK_TRUE(slot.cols == 512);
        }
        CaptureQuerySpec qs;
        qs.queries = 2;
        qs.seed = 0x5232343051564531ULL;
        qs.spread_positions = true;
        AttentionInput ci;
        CHECK_TRUE(make_capture_attention_input(capture.bundle, 0, qs, ci).ok());
        CHECK_TRUE(ci.shape.layers == 1);
        CHECK_TRUE(ci.shape.heads == 8);
        CHECK_TRUE(ci.shape.tokens == 22);
        CHECK_TRUE(ci.shape.dim == 64);
        CHECK_TRUE(ci.data_provenance.rfind("OBSERVED", 0) == 0);
        CHECK_TRUE(ci.query_provenance.rfind("SYNTHETIC", 0) == 0);

        AttentionInput ci2;
        CHECK_TRUE(make_capture_attention_input(capture.bundle, 0, qs, ci2).ok());
        CHECK_TRUE(tensor_sha256(ci.keys) == tensor_sha256(ci2.keys));
        CHECK_TRUE(tensor_sha256(ci.query) == tensor_sha256(ci2.query));

        AttentionEvalConfig cfg;
        cfg.top_k = 4;
        cfg.proxy_logits = 8;
        const AttentionEvalReport rep =
            evaluate_attention_fixture(ci, make_control_codec_set(), cfg);
        CHECK_TRUE(rep.fixture_label == "OBSERVED");
        CHECK_TRUE(rep.status.ok());
        CHECK_TRUE(rep.data_provenance.rfind("OBSERVED", 0) == 0);
    } else {
        CHECK_TRUE(capture.status.token().rfind("NODATA:", 0) == 0);
    }
}

} // namespace

int main() {
    test_status_tokens();
    test_hand_checked_attention();
    test_hand_checked_divergence();
    test_hand_checked_v_output_error();
    test_codec_ordering_and_pareto();
    test_determinism_receipt_tamper();
    test_guards_and_controls();
    test_capture_reader();
    if (g_failures != 0) {
        std::fprintf(stderr, "%d test(s) failed\n", g_failures);
        return 1;
    }
    std::printf("all kv_attention_eval tests passed\n");
    return 0;
}
