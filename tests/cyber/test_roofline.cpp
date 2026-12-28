// SPDX-License-Identifier: MIT
// Provenance-Declaration: cyber-llama fork addition (commit 128a487c7, module roofline; rights MIT-llama-fork; base LICENSE MIT, NOTICE.cyber.md).
// Origin: standard-engineering (analytical roofline cost model (standard performance formula, no external citation)).
// Clean-room: authored for cyber-llama from published algorithms, standard mathematics, public specifications and concept-level design notes; no third-party or sibling-repository code copied (NOTICE.cyber.md section 2).
// Provenance note: author declaration observed on disk; not an independent legal attestation.
// Standalone C++17 unit test for the deterministic inference roofline /
// cost model (R251). Zero external test framework dependencies.
//
// SYNTHETIC fixtures only: descriptors are invented, and every "measured"
// microbenchmark point is derived from the model under test with a fixed
// offset. Nothing here is a live benchmark or a hardware measurement. The
// model is classical CPU arithmetic; nothing here claims quantum advantage.

#include "cyber_llama/roofline.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <string>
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
            std::fprintf(stderr, "  [FAIL] %s:%d: %s%s%s\n",
                         file, line, expr, msg.empty() ? "" : " -- ", msg.c_str());
        }
    }

    void check_near(double actual, double expected, double tolerance,
                    const char * expr, const char * file, int line) {
        const double scale = std::max(1.0, std::fabs(expected));
        const bool ok = std::fabs(actual - expected) <= tolerance * scale;
        if (ok) {
            ++passed;
        } else {
            ++failed;
            std::fprintf(stderr,
                         "  [FAIL] %s:%d: %s (actual=%.17g expected=%.17g tol=%g)\n",
                         file, line, expr, actual, expected, tolerance);
        }
    }
};

TestRunner g_tr;

#define CHECK(expr) g_tr.check((expr), #expr, __FILE__, __LINE__)
#define CHECK_MSG(expr, msg) g_tr.check((expr), #expr, __FILE__, __LINE__, (msg))
#define CHECK_NEAR(actual, expected, tol) \
    g_tr.check_near((actual), (expected), (tol), #actual " ~= " #expected, __FILE__, __LINE__)

using namespace cyber_llama::roofline;

// -----------------------------------------------------------------------------
// Synthetic descriptors (all values are invented, not measurements)
// -----------------------------------------------------------------------------

RooflineHardware synthetic_hw() {
    RooflineHardware hw;
    hw.name = "synthetic-test-hardware";
    hw.kind = RooflineHardwareKind::Cpu;
    hw.present = true;
    hw.compute_tflops = 10.0;
    hw.bandwidth_gbps = 100.0;
    hw.kernel_efficiency = 1.0;
    hw.launch_overhead_us = 0.0;
    hw.memory_bytes = 16ull * 1024ull * 1024ull * 1024ull;
    hw.energy_pj_per_flop = 1.0;
    hw.energy_pj_per_byte = 5.0;
    hw.energy_pj_per_launch = 2000.0;
    return hw;
}

RooflineModel synthetic_model() {
    RooflineModel model;
    model.name = "synthetic-test-model";
    model.present = true;
    model.layers = 1;
    model.d_model = 1024;
    model.d_ff = 1024;
    model.n_heads = 8;
    model.n_kv_heads = 2;
    model.head_dim = 128; // heads * head_dim == d_model; kv_dim == 256
    model.weight_dtype = RooflineDtype::F32;
    model.activation_dtype = RooflineDtype::F32;
    model.kv_dtype = RooflineDtype::F32;
    return model;
}

RooflineWorkload workload(RooflineOp op, uint64_t tokens = 1,
                          uint64_t context = 0, uint64_t batch = 1) {
    RooflineWorkload w;
    w.op = op;
    w.tokens = tokens;
    w.context_tokens = context;
    w.batch = batch;
    return w;
}

bool reason_has_prefix(const RooflineEstimate & e, const char * prefix) {
    return std::string(roofline_code_reason(e.code)).rfind(prefix, 0) == 0;
}

bool digest_looks_canonical(const std::string & digest) {
    return digest.rfind("sha256:", 0) == 0 && digest.size() == 71;
}

// -----------------------------------------------------------------------------
// 1. Names, dtype table, claim boundary
// -----------------------------------------------------------------------------

void test_names_and_dtypes() {
    CHECK(std::string(roofline_code_reason(RooflineCode::Ok)) == "OK");
    CHECK(std::string(roofline_code_reason(RooflineCode::MissingHardware)) ==
          "NODATA:missing-hardware");
    CHECK(std::string(roofline_code_reason(RooflineCode::InsufficientMemory)) ==
          "RED:insufficient-memory");
    CHECK(roofline_code_is_red(RooflineCode::InsufficientMemory));
    CHECK(roofline_code_is_red(RooflineCode::ComputeLimit));
    CHECK(!roofline_code_is_red(RooflineCode::Overflow));

    const RooflineDtypeSpec f32 = roofline_dtype_spec(RooflineDtype::F32);
    CHECK(f32.known);
    CHECK_NEAR(f32.bytes_per_element, 4.0, 0.0);
    CHECK(!f32.quantized);

    const RooflineDtypeSpec q4 = roofline_dtype_spec(RooflineDtype::Q4_0);
    CHECK(q4.known);
    CHECK(q4.quantized);
    CHECK_NEAR(q4.bits_per_element, 4.5, 1e-12);
    CHECK_NEAR(q4.bytes_per_element, 18.0 / 32.0, 1e-12);

    const RooflineDtypeSpec bogus = roofline_dtype_spec(static_cast<RooflineDtype>(200));
    CHECK(!bogus.known);

    CHECK(std::string(roofline_op_name(RooflineOp::MatVec)) == "matvec");
    CHECK(std::string(roofline_op_name(RooflineOp::Decompression)) == "decompression");

    const std::string execution_class(roofline_execution_class());
    CHECK(execution_class.find("classical") != std::string::npos);
    CHECK(execution_class.find("quantum") == std::string::npos);
}

// -----------------------------------------------------------------------------
// 2. Hand-checked roofline regimes
//
// hw: compute peak = 10e12 * 1.0 FLOP/s, memory peak = 100e9 B/s,
//     ridge point = 100 FLOP/byte.
// model: d_model = d_ff = 1024, heads = 8, kv_heads = 2, head_dim = 128,
//        all dtypes F32 (4 B/elem), one layer.
// -----------------------------------------------------------------------------

void test_hand_checked_regimes() {
    const RooflineHardware hw = synthetic_hw();
    const RooflineModel model = synthetic_model();

    // MatVec, 1 token: macs = 1024^2, FLOPs = 2*1024^2 = 2097152.
    // weight = 1024^2*4 = 4194304 B, activation = 2*1024*4 = 8192 B.
    const RooflineEstimate matvec = roofline_estimate(hw, model, workload(RooflineOp::MatVec));
    CHECK(matvec.code == RooflineCode::Ok);
    CHECK(matvec.macs == 1048576ull);
    CHECK(matvec.flops == 2097152ull);
    CHECK(matvec.weight_bytes == 4194304ull);
    CHECK(matvec.activation_bytes == 8192ull);
    CHECK(matvec.kv_bytes == 0ull);
    CHECK(matvec.total_bytes == 4202496ull);
    CHECK_NEAR(matvec.compute_time_us, 0.2097152, 1e-12);
    CHECK_NEAR(matvec.memory_time_us, 42.02496, 1e-12);
    CHECK_NEAR(matvec.predicted_time_us, 42.02496, 1e-12);
    CHECK_NEAR(matvec.ridge_point, 100.0, 1e-12);
    CHECK_NEAR(matvec.arithmetic_intensity, 2097152.0 / 4202496.0, 1e-12);
    CHECK(matvec.bottleneck == RooflineBottleneck::Memory);

    // FFN, 1024 tokens: macs = 2*1024*1024*1024, FLOPs = 4294967296.
    // weight = activation = 2*1024*1024*4 = 8388608 B.
    const RooflineEstimate ffn =
            roofline_estimate(hw, model, workload(RooflineOp::Ffn, 1024));
    CHECK(ffn.code == RooflineCode::Ok);
    CHECK(ffn.macs == 2147483648ull);
    CHECK(ffn.flops == 4294967296ull);
    CHECK(ffn.weight_bytes == 8388608ull);
    CHECK(ffn.activation_bytes == 8388608ull);
    CHECK_NEAR(ffn.compute_time_us, 429.4967296, 1e-12);
    CHECK_NEAR(ffn.memory_time_us, 167.77216, 1e-12);
    CHECK_NEAR(ffn.predicted_time_us, 429.4967296, 1e-12);
    CHECK(ffn.bottleneck == RooflineBottleneck::Compute);

    // Attention, 1 token over 1024 context:
    // proj macs = 1024^2 + 2*1024*256 + 1024^2 = 2621440
    // score macs = 2*1*1024*128*8 = 2097152  => 4718592 macs
    // weight = (2*1024^2 + 2*1024*256)*4 = 10485760 B
    // KV = 2*1*1024*256*4 = 2097152 B, activation = 8192 B
    const RooflineEstimate attention =
            roofline_estimate(hw, model, workload(RooflineOp::Attention, 1, 1024));
    CHECK(attention.code == RooflineCode::Ok);
    CHECK(attention.macs == 4718592ull);
    CHECK(attention.weight_bytes == 10485760ull);
    CHECK(attention.kv_bytes == 2097152ull);
    CHECK(attention.total_bytes == 12591104ull);
    CHECK_NEAR(attention.compute_time_us, 0.9437184, 1e-12);
    CHECK_NEAR(attention.memory_time_us, 125.91104, 1e-12);
    CHECK(attention.bottleneck == RooflineBottleneck::Memory);

    // Balanced: choose bandwidth so the ridge point equals this matvec's
    // arithmetic intensity; compute and memory bounds then coincide.
    const RooflineWork matvec_work = roofline_derive_work(model, workload(RooflineOp::MatVec));
    CHECK(matvec_work.valid());
    const double ai = static_cast<double>(matvec_work.flops) /
                      static_cast<double>(matvec_work.total_bytes);
    RooflineHardware balanced_hw = hw;
    balanced_hw.bandwidth_gbps =
            balanced_hw.compute_tflops * 1.0e12 * balanced_hw.kernel_efficiency / ai / 1.0e9;
    const RooflineEstimate balanced =
            roofline_estimate(balanced_hw, model, workload(RooflineOp::MatVec));
    CHECK(balanced.code == RooflineCode::Ok);
    CHECK(balanced.bottleneck == RooflineBottleneck::Balanced);
    CHECK_NEAR(balanced.compute_time_us, balanced.memory_time_us, 1e-12);

    // Launch-bound: a tiny op with a large launch overhead.
    RooflineHardware launch_hw = hw;
    launch_hw.launch_overhead_us = 1000.0;
    const RooflineEstimate launch =
            roofline_estimate(launch_hw, model, workload(RooflineOp::MatVec));
    CHECK(launch.bottleneck == RooflineBottleneck::Launch);
    CHECK_NEAR(launch.predicted_time_us, 1000.0 + 42.02496, 1e-12);

    // Regime table for every op (synthetic descriptors).
    struct RegimeRow {
        RooflineOp op;
        RooflineBottleneck expected;
    };
    const RegimeRow rows[] = {
        {RooflineOp::MatVec, RooflineBottleneck::Memory},
        {RooflineOp::Attention, RooflineBottleneck::Memory},
        {RooflineOp::Ffn, RooflineBottleneck::Compute},
        {RooflineOp::Prefill, RooflineBottleneck::Compute},
        {RooflineOp::Decode, RooflineBottleneck::Memory},
    };
    for (const RegimeRow & row : rows) {
        const uint64_t tokens = (row.op == RooflineOp::Ffn || row.op == RooflineOp::Prefill)
                                        ? 1024u : 1u;
        const RooflineEstimate e =
                roofline_estimate(hw, model, workload(row.op, tokens, 2048));
        CHECK_MSG(e.code == RooflineCode::Ok, roofline_op_name(row.op));
        CHECK_MSG(e.bottleneck == row.expected, roofline_op_name(row.op));
        CHECK_NEAR(e.predicted_time_us,
                   std::max(e.compute_time_us, e.memory_time_us) + e.launch_time_us,
                   1e-15);
        CHECK(e.compute_utilization >= 0.0 && e.compute_utilization <= 1.0);
        CHECK(e.memory_utilization >= 0.0 && e.memory_utilization <= 1.0);
    }

    // Codec ops are pure data movement.
    RooflineWorkload compress = workload(RooflineOp::Compression);
    compress.io_bytes = 1024ull * 1024ull;
    compress.compression_ratio = 4.0;
    const RooflineEstimate c = roofline_estimate(hw, model, compress);
    CHECK(c.code == RooflineCode::Ok);
    CHECK(c.io_bytes == 1048576ull + 262144ull);
    CHECK(c.macs == 524288ull);
    CHECK(c.bottleneck == RooflineBottleneck::Memory);

    RooflineWorkload decompress = workload(RooflineOp::Decompression);
    decompress.io_bytes = 1024ull * 1024ull;
    decompress.compression_ratio = 4.0;
    const RooflineEstimate d = roofline_estimate(hw, model, decompress);
    CHECK(d.code == RooflineCode::Ok);
    CHECK(d.total_bytes == c.total_bytes); // symmetric payload movement
    CHECK(d.macs == c.macs);
}

// -----------------------------------------------------------------------------
// 3. Monotonic bandwidth / compute scaling and batch / quant effects
// -----------------------------------------------------------------------------

void test_monotonic_scaling() {
    const RooflineModel model = synthetic_model();

    // Memory-bound matvec: more bandwidth never increases predicted time.
    double previous = std::numeric_limits<double>::infinity();
    for (const double bandwidth : {25.0, 50.0, 100.0, 200.0, 400.0}) {
        RooflineHardware hw = synthetic_hw();
        hw.bandwidth_gbps = bandwidth;
        const RooflineEstimate e = roofline_estimate(hw, model, workload(RooflineOp::MatVec));
        CHECK(e.code == RooflineCode::Ok);
        CHECK(e.predicted_time_us <= previous);
        previous = e.predicted_time_us;
    }

    // Compute-bound FFN: more compute never increases predicted time.
    previous = std::numeric_limits<double>::infinity();
    for (const double compute : {2.5, 5.0, 10.0, 20.0}) {
        RooflineHardware hw = synthetic_hw();
        hw.compute_tflops = compute;
        const RooflineEstimate e =
                roofline_estimate(hw, model, workload(RooflineOp::Ffn, 4096));
        CHECK(e.code == RooflineCode::Ok);
        CHECK(e.bottleneck == RooflineBottleneck::Compute);
        CHECK(e.predicted_time_us <= previous);
        previous = e.predicted_time_us;
    }

    // Batch effect: more tokens means more work, never less predicted time.
    const RooflineHardware hw = synthetic_hw();
    previous = 0.0;
    for (const uint64_t tokens : {1ull, 2ull, 4ull, 8ull, 16ull}) {
        const RooflineEstimate e =
                roofline_estimate(hw, model, workload(RooflineOp::MatVec, tokens));
        CHECK(e.code == RooflineCode::Ok);
        CHECK(e.predicted_time_us >= previous);
        previous = e.predicted_time_us;
    }

    // Quantization effect: 4-bit weights move fewer bytes than F32.
    RooflineModel quant = model;
    quant.weight_dtype = RooflineDtype::Q4_0;
    const RooflineEstimate f32 = roofline_estimate(hw, model, workload(RooflineOp::MatVec));
    const RooflineEstimate q4 = roofline_estimate(hw, quant, workload(RooflineOp::MatVec));
    CHECK(q4.code == RooflineCode::Ok);
    CHECK(q4.weight_bytes < f32.weight_bytes);
    CHECK(q4.total_bytes < f32.total_bytes);
    CHECK(q4.predicted_time_us < f32.predicted_time_us);
    CHECK(q4.flops == f32.flops); // quantized weights, same math

    // Longer context grows KV bytes and the compute share of attention.
    const RooflineEstimate short_ctx =
            roofline_estimate(hw, model, workload(RooflineOp::Attention, 1, 128));
    const RooflineEstimate long_ctx =
            roofline_estimate(hw, model, workload(RooflineOp::Attention, 1, 8192));
    CHECK(long_ctx.kv_bytes > short_ctx.kv_bytes);
    CHECK(long_ctx.predicted_time_us > short_ctx.predicted_time_us);
    CHECK(long_ctx.compute_time_us / long_ctx.predicted_time_us >
          short_ctx.compute_time_us / short_ctx.predicted_time_us);

    // Batch attention: KV reads scale with the batch.
    const RooflineEstimate batch1 =
            roofline_estimate(hw, model, workload(RooflineOp::Attention, 1, 1024, 1));
    const RooflineEstimate batch4 =
            roofline_estimate(hw, model, workload(RooflineOp::Attention, 1, 1024, 4));
    CHECK(batch4.kv_bytes == 4ull * batch1.kv_bytes);
    CHECK(batch4.predicted_time_us > batch1.predicted_time_us);

    // Compression ratio: higher ratio writes fewer bytes.
    RooflineWorkload codec = workload(RooflineOp::Compression);
    codec.io_bytes = 1024ull * 1024ull;
    codec.compression_ratio = 2.0;
    const RooflineEstimate ratio2 = roofline_estimate(hw, model, codec);
    codec.compression_ratio = 8.0;
    const RooflineEstimate ratio8 = roofline_estimate(hw, model, codec);
    CHECK(ratio8.total_bytes < ratio2.total_bytes);
    CHECK(ratio8.predicted_time_us < ratio2.predicted_time_us);
}

// -----------------------------------------------------------------------------
// 4. Decomposition: Prefill == layers * (Attention + Ffn)
// -----------------------------------------------------------------------------

void test_decomposition_sum() {
    const RooflineModel model = synthetic_model();
    const RooflineWorkload attn = workload(RooflineOp::Attention, 512, 512);
    const RooflineWorkload ffn = workload(RooflineOp::Ffn, 512);
    const RooflineWorkload prefill = workload(RooflineOp::Prefill, 512, 512);

    const RooflineWork a = roofline_derive_work(model, attn);
    const RooflineWork f = roofline_derive_work(model, ffn);
    const RooflineWork p = roofline_derive_work(model, prefill);
    CHECK(a.valid() && f.valid() && p.valid());
    CHECK(p.macs == a.macs + f.macs);
    CHECK(p.flops == a.flops + f.flops);
    CHECK(p.weight_bytes == a.weight_bytes + f.weight_bytes);
    CHECK(p.kv_bytes == a.kv_bytes + f.kv_bytes);
    CHECK(p.activation_bytes == a.activation_bytes + f.activation_bytes);
    CHECK(p.total_bytes == a.total_bytes + f.total_bytes);
    CHECK(p.launches == a.launches + f.launches);

    RooflineModel four = model;
    four.layers = 4;
    const RooflineWork p4 = roofline_derive_work(four, prefill);
    CHECK(p4.valid());
    CHECK(p4.macs == 4ull * p.macs);
    CHECK(p4.total_bytes == 4ull * p.total_bytes);
    CHECK(p4.launches == 4ull * p.launches);

    // Decode is the same decomposition at one token with a populated KV.
    const RooflineWork dec = roofline_derive_work(model, workload(RooflineOp::Decode, 1, 2048));
    const RooflineWork dec_attn =
            roofline_derive_work(model, workload(RooflineOp::Attention, 1, 2048));
    const RooflineWork dec_ffn = roofline_derive_work(model, workload(RooflineOp::Ffn, 1));
    CHECK(dec.valid() && dec_attn.valid() && dec_ffn.valid());
    CHECK(dec.macs == dec_attn.macs + dec_ffn.macs);
    CHECK(dec.total_bytes == dec_attn.total_bytes + dec_ffn.total_bytes);
}

// -----------------------------------------------------------------------------
// 5. Energy model (hand-checked)
// -----------------------------------------------------------------------------

void test_energy() {
    RooflineHardware hw = synthetic_hw();
    hw.energy_pj_per_flop = 2.0;
    hw.energy_pj_per_byte = 3.0;
    hw.energy_pj_per_launch = 100.0;
    const RooflineModel model = synthetic_model();

    const RooflineEstimate e = roofline_estimate(hw, model, workload(RooflineOp::MatVec));
    CHECK(e.code == RooflineCode::Ok);
    // 2097152 FLOP * 2 + 4202496 B * 3 + 1 launch * 100 = 16801892 pJ
    CHECK_NEAR(e.energy_pj, 16801892.0, 1e-15);
    CHECK_NEAR(e.energy_nj, 16801.892, 1e-12);

    RooflineModel quant = model;
    quant.weight_dtype = RooflineDtype::Q4_0;
    const RooflineEstimate q4 = roofline_estimate(hw, quant, workload(RooflineOp::MatVec));
    CHECK(q4.energy_pj < e.energy_pj); // fewer bytes moved
}

// -----------------------------------------------------------------------------
// 6. Synthetic measured-vs-predicted calibration and matched controls
// -----------------------------------------------------------------------------

void test_calibration() {
    const RooflineHardware hw = synthetic_hw();
    const RooflineModel model = synthetic_model();

    const RooflineEstimate mem_point =
            roofline_estimate(hw, model, workload(RooflineOp::MatVec));
    const RooflineEstimate cmp_point =
            roofline_estimate(hw, model, workload(RooflineOp::Ffn, 1024));
    CHECK(mem_point.code == RooflineCode::Ok);
    CHECK(cmp_point.code == RooflineCode::Ok);

    std::vector<RooflineMicrobenchPoint> points;
    points.push_back({"synthetic-memory-bound", workload(RooflineOp::MatVec),
                      mem_point.predicted_time_us * 1.02});
    points.push_back({"synthetic-compute-bound", workload(RooflineOp::Ffn, 1024),
                      cmp_point.predicted_time_us * 0.97});

    const RooflineCalibration cal = roofline_calibrate(hw, model, points, 0.25);
    CHECK(cal.code == RooflineCode::Ok);
    CHECK(cal.points == 2u);
    CHECK(cal.valid_points == 2u);
    CHECK(cal.roofline_max_rel_error < 0.05);
    CHECK(cal.roofline_within_tolerance);
    CHECK(cal.roofline_beats_flops_only);
    CHECK(cal.roofline_beats_bytes_only);
    CHECK(cal.roofline_beats_both);
    CHECK(cal.flops_only.mean_rel_error > cal.roofline_mean_rel_error);
    CHECK(cal.bytes_only.mean_rel_error > cal.roofline_mean_rel_error);
    CHECK(cal.flops_only.name == "flops-only");
    CHECK(cal.bytes_only.name == "bytes-only");
    CHECK(digest_looks_canonical(cal.digest));
    CHECK(roofline_calibration_verify(cal, cal.digest));

    // Determinism and tamper detection on the calibration receipt.
    const RooflineCalibration again = roofline_calibrate(hw, model, points, 0.25);
    CHECK(again.canonical == cal.canonical);
    CHECK(again.digest == cal.digest);
    RooflineCalibration tampered = cal;
    tampered.roofline_max_rel_error += 1.0;
    CHECK(!roofline_calibration_verify(tampered, cal.digest));
    RooflineCalibration tampered_text = cal;
    tampered_text.canonical += "x";
    CHECK(!roofline_calibration_verify(tampered_text, cal.digest));

    // Negative control: predictions 3x off are outside tolerance.
    std::vector<RooflineMicrobenchPoint> bad;
    bad.push_back({"synthetic-memory-bound", workload(RooflineOp::MatVec),
                   mem_point.predicted_time_us * 3.0});
    bad.push_back({"synthetic-compute-bound", workload(RooflineOp::Ffn, 1024),
                   cmp_point.predicted_time_us * 3.0});
    const RooflineCalibration bad_cal = roofline_calibrate(hw, model, bad, 0.25);
    CHECK(bad_cal.code == RooflineCode::Ok);
    CHECK(!bad_cal.roofline_within_tolerance);

    // Typed guards on calibration inputs.
    const RooflineCalibration empty = roofline_calibrate(hw, model, {}, 0.25);
    CHECK(empty.code == RooflineCode::NoData);
    CHECK(digest_looks_canonical(empty.digest));

    std::vector<RooflineMicrobenchPoint> nonfinite;
    nonfinite.push_back({"synthetic-nonfinite", workload(RooflineOp::MatVec),
                         std::numeric_limits<double>::quiet_NaN()});
    CHECK(roofline_calibrate(hw, model, nonfinite, 0.25).code == RooflineCode::NonFinite);

    std::vector<RooflineMicrobenchPoint> zero;
    zero.push_back({"synthetic-zero", workload(RooflineOp::MatVec), 0.0});
    CHECK(roofline_calibrate(hw, model, zero, 0.25).code == RooflineCode::InvalidArgument);

    CHECK(roofline_calibrate(hw, model, points, 0.0).code == RooflineCode::InvalidArgument);

    // A point whose estimate is invalid is excluded; all-invalid is typed.
    RooflineModel broken = model;
    broken.present = false;
    std::vector<RooflineMicrobenchPoint> missing_model;
    missing_model.push_back({"synthetic-missing-model", workload(RooflineOp::MatVec), 1.0});
    CHECK(roofline_calibrate(hw, broken, missing_model, 0.25).code ==
          RooflineCode::MissingModel);
}

// -----------------------------------------------------------------------------
// 7. Typed guards (NODATA / RED)
// -----------------------------------------------------------------------------

void test_guards() {
    const RooflineHardware hw = synthetic_hw();
    const RooflineModel model = synthetic_model();
    const RooflineWorkload w = workload(RooflineOp::MatVec);

    {
        RooflineHardware bad = hw;
        bad.present = false;
        const RooflineEstimate e = roofline_estimate(bad, model, w);
        CHECK(e.code == RooflineCode::MissingHardware);
        CHECK(reason_has_prefix(e, "NODATA:missing-hardware"));
        CHECK(e.predicted_time_us == 0.0);
        CHECK(e.total_bytes == 0ull);
    }
    {
        RooflineHardware bad = hw;
        bad.kind = RooflineHardwareKind::Unknown;
        CHECK(roofline_estimate(bad, model, w).code == RooflineCode::UnknownHardware);
    }
    {
        RooflineHardware bad = hw;
        bad.compute_tflops = std::numeric_limits<double>::infinity();
        CHECK(roofline_estimate(bad, model, w).code == RooflineCode::NonFinite);
    }
    {
        RooflineHardware bad = hw;
        bad.compute_tflops = 0.0;
        CHECK(roofline_estimate(bad, model, w).code == RooflineCode::InvalidHardware);
    }
    {
        RooflineHardware bad = hw;
        bad.kernel_efficiency = 1.5;
        CHECK(roofline_estimate(bad, model, w).code == RooflineCode::InvalidHardware);
    }
    {
        RooflineHardware bad = hw;
        bad.bandwidth_gbps = -1.0;
        CHECK(roofline_estimate(bad, model, w).code == RooflineCode::InvalidHardware);
    }
    {
        RooflineModel bad = model;
        bad.present = false;
        CHECK(roofline_estimate(hw, bad, w).code == RooflineCode::MissingModel);
    }
    {
        RooflineModel bad = model;
        bad.n_kv_heads = 3; // 8 % 3 != 0
        CHECK(roofline_estimate(hw, bad, w).code == RooflineCode::InvalidShape);
    }
    {
        RooflineModel bad = model;
        bad.weight_dtype = static_cast<RooflineDtype>(200);
        CHECK(roofline_estimate(hw, bad, w).code == RooflineCode::InvalidDtype);
    }
    {
        RooflineWorkload bad = w;
        bad.tokens = 0;
        CHECK(roofline_estimate(hw, model, bad).code == RooflineCode::InvalidShape);
    }
    {
        RooflineWorkload bad = workload(RooflineOp::Compression);
        bad.io_bytes = 0;
        CHECK(roofline_estimate(hw, model, bad).code == RooflineCode::InvalidShape);
    }
    {
        RooflineWorkload bad = workload(RooflineOp::Compression);
        bad.io_bytes = 1024;
        bad.compression_ratio = 0.5;
        CHECK(roofline_estimate(hw, model, bad).code == RooflineCode::InvalidShape);
    }
    {
        RooflineWorkload bad = workload(RooflineOp::Compression);
        bad.io_bytes = 1024;
        bad.compression_ratio = std::numeric_limits<double>::quiet_NaN();
        CHECK(roofline_estimate(hw, model, bad).code == RooflineCode::NonFinite);
    }
    {
        // 64-bit overflow in d_model * d_model.
        RooflineModel huge = model;
        huge.d_model = 1ull << 40;
        huge.n_heads = 1;
        huge.n_kv_heads = 1;
        huge.head_dim = 1;
        huge.d_ff = 1;
        CHECK(roofline_estimate(hw, huge, w).code == RooflineCode::Overflow);
    }
    {
        RooflineHardware small = hw;
        small.memory_bytes = 1024; // far below the matvec working set
        const RooflineEstimate e = roofline_estimate(small, model, w);
        CHECK(e.code == RooflineCode::InsufficientMemory);
        CHECK(roofline_code_is_red(e.code));
        CHECK(reason_has_prefix(e, "RED:insufficient-memory"));
        CHECK(!e.memory_fits);
        CHECK(e.predicted_time_us > 0.0); // RED keeps the model numbers
    }
    {
        const RooflineEstimate e = roofline_estimate(hw, model, w, 1.0e-9);
        CHECK(e.code == RooflineCode::ComputeLimit);
        CHECK(roofline_code_is_red(e.code));
        CHECK(reason_has_prefix(e, "RED:compute-limit"));
    }
    {
        CHECK(roofline_estimate(hw, model, w, -1.0).code == RooflineCode::InvalidArgument);
        CHECK(roofline_estimate(hw, model, w,
                                std::numeric_limits<double>::infinity()).code ==
              RooflineCode::NonFinite);
    }
}

// -----------------------------------------------------------------------------
// 8. Determinism, canonical receipts, tamper detection
// -----------------------------------------------------------------------------

void test_determinism_and_tamper() {
    const RooflineHardware hw = synthetic_hw();
    const RooflineModel model = synthetic_model();

    const RooflineEstimate first = roofline_estimate(hw, model, workload(RooflineOp::Decode, 1, 4096));
    const RooflineEstimate second = roofline_estimate(hw, model, workload(RooflineOp::Decode, 1, 4096));
    CHECK(first.code == RooflineCode::Ok);
    CHECK(roofline_estimate_canonical(first) == roofline_estimate_canonical(second));
    CHECK(roofline_estimate_digest(first) == roofline_estimate_digest(second));
    CHECK(digest_looks_canonical(roofline_estimate_digest(first)));

    const RooflineReport report = roofline_make_report(first);
    CHECK(report.canonical == roofline_estimate_canonical(first));
    CHECK(report.digest == roofline_estimate_digest(first));
    CHECK(roofline_estimate_verify(first, report.digest));
    CHECK(roofline_report_status(report) == RooflineCode::Ok);

    RooflineReport tampered = report;
    tampered.estimate.predicted_time_us += 1.0;
    CHECK(!roofline_estimate_verify(tampered.estimate, report.digest));
    CHECK(roofline_report_status(tampered) == RooflineCode::TamperedReceipt);
    CHECK(std::string(roofline_code_reason(RooflineCode::TamperedReceipt)) ==
          "NODATA:tampered-receipt");

    RooflineReport tampered_field = report;
    tampered_field.estimate.kv_bytes += 1;
    CHECK(roofline_report_status(tampered_field) == RooflineCode::TamperedReceipt);

    RooflineReport tampered_text = report;
    tampered_text.canonical += "x";
    CHECK(roofline_report_status(tampered_text) == RooflineCode::TamperedReceipt);

    // A RED estimate is still a verifiable receipt carrying its refusal code.
    RooflineHardware small = hw;
    small.memory_bytes = 1024;
    const RooflineReport red =
            roofline_make_report(roofline_estimate(small, model, workload(RooflineOp::MatVec)));
    CHECK(red.estimate.code == RooflineCode::InsufficientMemory);
    CHECK(roofline_report_status(red) == RooflineCode::InsufficientMemory);
}

} // namespace

int main() {
    std::printf("R251 roofline tests (SYNTHETIC descriptors and fixtures only; "
                "not a live benchmark)\n");
    test_names_and_dtypes();
    test_hand_checked_regimes();
    test_monotonic_scaling();
    test_decomposition_sum();
    test_energy();
    test_calibration();
    test_guards();
    test_determinism_and_tamper();
    std::printf("roofline: %d passed, %d failed\n", g_tr.passed, g_tr.failed);
    return g_tr.failed == 0 ? 0 : 1;
}
