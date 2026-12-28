// Clean-room C++17 unit test for cyber_llama::rope (R148).
// Synthetic descriptors only; no model files, GPU, or network access.
//
// Compile:
//   g++ -std=c++17 -O2 -Wall -Wextra -Werror -Iinclude
//       tests/cyber/test_rope_context.cpp src/cyber/rope_context.cpp
//       -o /tmp/opencode/r148/test_rope_context

#include "cyber_llama/rope_context.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <optional>
#include <string>
#include <vector>

namespace {

using namespace cyber_llama::rope;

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

bool close(double a, double b, double relative = 1e-12) {
    return std::fabs(a - b) <=
           relative * std::max(1.0, std::max(std::fabs(a), std::fabs(b)));
}

bool starts_with(const std::string & text, const std::string & prefix) {
    return text.size() >= prefix.size() && text.compare(0, prefix.size(), prefix) == 0;
}

RopeDescriptor make_descriptor(uint32_t dim = 8, double base = 10000.0,
                               uint32_t n_ctx = 128) {
    RopeDescriptor d;
    d.rope_dim = dim;
    d.freq_base = base;
    d.n_ctx_train = n_ctx;
    return d;
}

// ---------------------------------------------------------------------------
// Status vocabulary + SHA-256 primitive
// ---------------------------------------------------------------------------

void test_status_and_sha() {
    CHECK(rope_status_is_ok(RopeStatus::Ok));
    CHECK(!rope_status_fail_closed(RopeStatus::Ok));
    CHECK(rope_status_fail_closed(RopeStatus::OverContext));
    CHECK(std::string(rope_status_reason(RopeStatus::Ok)) == "OK");
    CHECK(starts_with(rope_status_reason(RopeStatus::MissingField), "NODATA:"));
    CHECK(starts_with(rope_status_reason(RopeStatus::UnsupportedScaling), "NODATA:"));
    CHECK(starts_with(rope_status_reason(RopeStatus::UnsupportedRopeType), "NODATA:"));
    CHECK(starts_with(rope_status_reason(RopeStatus::RopeDisabled), "NODATA:"));
    CHECK(starts_with(rope_status_reason(RopeStatus::OverContext), "RED:"));
    CHECK(starts_with(rope_status_reason(RopeStatus::NonFinite), "RED:"));
    CHECK(starts_with(rope_status_reason(RopeStatus::ExtrapolationExceeded), "RED:"));
    CHECK(starts_with(rope_status_reason(RopeStatus::InvalidRopeDim), "RED:"));
    CHECK(std::string(rope_status_name(RopeStatus::OverContext)) == "over-context");
    CHECK(std::string(rope_scaling_kind_name(RopeScalingKind::Yarn)) == "yarn");
    CHECK(std::string(rope_layout_name(RopeLayout::HalfSplit)) == "half-split");
    CHECK(std::string(context_policy_name(ContextPolicy::ClampToNative)) ==
          "clamp-to-native");

    // SHA-256 known vectors.
    CHECK(rope_sha256_hex("") ==
          "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
    CHECK(rope_sha256_hex("abc") ==
          "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
    CHECK(rope_sha256_hex("abc") != rope_sha256_hex("abd"));
}

// ---------------------------------------------------------------------------
// Base frequencies, cos/sin table correctness
// ---------------------------------------------------------------------------

void test_base_frequencies_and_table() {
    const RopeDescriptor d = make_descriptor();
    std::vector<double> inv;
    std::string reason;
    CHECK(rope_base_inv_freq(d, &inv, &reason) == RopeStatus::Ok);
    CHECK(reason == "OK");
    CHECK(inv.size() == 4u);
    for (size_t i = 0; i < inv.size(); ++i) {
        const double expected = std::pow(10000.0, -2.0 * double(i) / 8.0);
        CHECK(close(inv[i], expected));
        CHECK(inv[i] > 0.0);
        if (i > 0) {
            CHECK(inv[i] < inv[i - 1]);
        }
    }

    RopeTable table;
    CHECK(build_rope_table(d, 16, &table) == RopeStatus::Ok);
    CHECK(table.rope_dim == 8u);
    CHECK(table.half_dim == 4u);
    CHECK(table.n_positions == 16u);
    CHECK(table.cos.size() == 64u);
    CHECK(table.sin.size() == 64u);
    CHECK(!table.beyond_native);
    CHECK(table.policy_note == "OK");
    CHECK(table.mscale == 1.0);
    for (uint32_t position = 0; position < table.n_positions; ++position) {
        for (uint32_t i = 0; i < table.half_dim; ++i) {
            const double phase = double(position) * inv[i];
            const size_t index = size_t(position) * table.half_dim + i;
            CHECK(close(table.cos[index], std::cos(phase)));
            CHECK(close(table.sin[index], std::sin(phase)));
        }
    }
    CHECK(verify_rope_table(table));

    // Per-position helper agrees with the table.
    std::vector<double> cos_row;
    std::vector<double> sin_row;
    CHECK(rope_cos_sin_at(d, 5, &cos_row, &sin_row) == RopeStatus::Ok);
    CHECK(cos_row.size() == 4u);
    for (uint32_t i = 0; i < 4u; ++i) {
        CHECK(close(cos_row[i], table.cos[size_t(5) * 4u + i]));
        CHECK(close(sin_row[i], table.sin[size_t(5) * 4u + i]));
    }
}

// ---------------------------------------------------------------------------
// Pair layout
// ---------------------------------------------------------------------------

void test_pair_layout() {
    RopeDescriptor d = make_descriptor();
    d.layout = RopeLayout::HalfSplit;
    uint32_t i0 = 99;
    uint32_t i1 = 99;
    rope_pair_indices(d, 0, &i0, &i1);
    CHECK(i0 == 0u && i1 == 4u);
    rope_pair_indices(d, 3, &i0, &i1);
    CHECK(i0 == 3u && i1 == 7u);
    d.layout = RopeLayout::Adjacent;
    rope_pair_indices(d, 0, &i0, &i1);
    CHECK(i0 == 0u && i1 == 1u);
    rope_pair_indices(d, 3, &i0, &i1);
    CHECK(i0 == 6u && i1 == 7u);
    rope_pair_indices(d, 4, &i0, &i1); // out of range
    CHECK(i0 == 0u && i1 == 0u);
}

// ---------------------------------------------------------------------------
// Linear scaling
// ---------------------------------------------------------------------------

void test_linear_scaling() {
    RopeDescriptor d = make_descriptor();
    d.scaling.kind = RopeScalingKind::Linear;
    d.scaling.factor = 4.0;
    std::vector<double> native;
    std::vector<double> scaled;
    CHECK(rope_base_inv_freq(d, &native) == RopeStatus::Ok);
    CHECK(rope_scaled_inv_freq(d, &scaled) == RopeStatus::Ok);
    for (size_t i = 0; i < native.size(); ++i) {
        CHECK(close(scaled[i], native[i] / 4.0));
        if (i > 0) {
            CHECK(scaled[i] < scaled[i - 1]);
        }
    }

    ExtrapolationDiagnostics diag;
    CHECK(diagnose_extrapolation(d, 512, &diag) == RopeStatus::Ok);
    CHECK(diag.within_declared_range);
    CHECK(!diag.within_native);
    CHECK(diag.admissible);
    CHECK(close(diag.relative_position_bound, 4.0));
    CHECK(diag.phase_error_rad >= 0.0);
    CHECK(diag.phase_error_rad <= 3.14159265358979323846 + 1e-12);
    CHECK(diag.phase_error_ratio <= 1.0 + 1e-12);
    CHECK(diag.declared_factor == 4.0);

    // Relative distance: every pair is compressed by exactly the factor.
    for (size_t i = 0; i < native.size(); ++i) {
        CHECK(close(native[i] / scaled[i], 4.0));
    }
}

// ---------------------------------------------------------------------------
// NTK-aware scaling
// ---------------------------------------------------------------------------

void test_ntk_scaling() {
    RopeDescriptor d = make_descriptor();
    d.scaling.kind = RopeScalingKind::Ntk;
    d.scaling.factor = 2.0;
    std::vector<double> native;
    std::vector<double> scaled;
    CHECK(rope_base_inv_freq(d, &native) == RopeStatus::Ok);
    CHECK(rope_scaled_inv_freq(d, &scaled) == RopeStatus::Ok);
    const double scaled_base = 10000.0 * std::pow(2.0, 8.0 / 6.0);
    CHECK(close(scaled[0], 1.0));
    for (uint32_t i = 0; i < 4; ++i) {
        const double expected = std::pow(scaled_base, -2.0 * double(i) / 8.0);
        CHECK(close(scaled[i], expected));
        if (i > 0) {
            CHECK(scaled[i] < native[i]);
        }
    }

    // NTK with a 2-D rotary slice is undefined (d/(d-2) divides by zero).
    RopeDescriptor tiny = make_descriptor(2);
    tiny.scaling.kind = RopeScalingKind::Ntk;
    tiny.scaling.factor = 2.0;
    std::vector<double> inv;
    std::string reason;
    CHECK(rope_scaled_inv_freq(tiny, &inv, &reason) == RopeStatus::UnsupportedScaling);
    CHECK(starts_with(reason, "NODATA:"));
}

// ---------------------------------------------------------------------------
// YaRN-style piecewise scaling
// ---------------------------------------------------------------------------

void test_yarn_scaling() {
    RopeDescriptor d = make_descriptor(64, 10000.0, 4096);
    d.scaling.kind = RopeScalingKind::Yarn;
    d.scaling.factor = 4.0;
    d.scaling.beta_fast = 32.0;
    d.scaling.beta_slow = 1.0;

    std::vector<double> native;
    std::vector<double> scaled;
    CHECK(rope_base_inv_freq(d, &native) == RopeStatus::Ok);
    CHECK(rope_scaled_inv_freq(d, &scaled) == RopeStatus::Ok);

    const double mscale = 0.1 * std::log(4.0) + 1.0;
    CHECK(close(rope_yarn_mscale(d.scaling), mscale));
    CHECK(rope_yarn_mscale(RopeScaling{}) == 1.0);
    CHECK(rope_yarn_ramp(2.0, 6.0, 0) == 1.0);
    CHECK(rope_yarn_ramp(2.0, 6.0, 8) == 0.0);
    CHECK(close(rope_yarn_ramp(2.0, 6.0, 4), 0.5));

    // Low pairs extrapolate, high pairs interpolate, everything in between.
    CHECK(scaled[0] == native[0]);
    CHECK(close(scaled[31], native[31] / 4.0));
    for (size_t i = 0; i < native.size(); ++i) {
        CHECK(scaled[i] <= native[i] + 1e-15);
        CHECK(scaled[i] >= native[i] / 4.0 - 1e-15);
        if (i > 0) {
            CHECK(scaled[i] <= scaled[i - 1] + 1e-15);
        }
    }
    CHECK(scaled[15] < native[15]);
    CHECK(scaled[15] > native[15] / 4.0);

    RopeTable table;
    CHECK(build_rope_table(d, 8, &table) == RopeStatus::Ok);
    CHECK(close(table.mscale, mscale));
    CHECK(verify_rope_table(table));
    for (uint32_t position = 0; position < table.n_positions; ++position) {
        for (uint32_t i = 0; i < table.half_dim; ++i) {
            const double phase = double(position) * scaled[i];
            const size_t index = size_t(position) * table.half_dim + i;
            CHECK(close(table.cos[index], std::cos(phase) * mscale));
            CHECK(close(table.sin[index], std::sin(phase) * mscale));
        }
    }

    ExtrapolationDiagnostics diag;
    CHECK(diagnose_extrapolation(d, 16384, &diag) == RopeStatus::Ok);
    CHECK(diag.within_declared_range);
    CHECK(close(diag.relative_position_bound, 4.0));
}

// ---------------------------------------------------------------------------
// Matched native control
// ---------------------------------------------------------------------------

void test_native_control_parity() {
    RopeDescriptor d = make_descriptor(32, 10000.0, 256);
    d.scaling.kind = RopeScalingKind::Yarn;
    d.scaling.factor = 2.0;
    d.layout = RopeLayout::Adjacent;
    d.imrope = true;
    d.sliding_window = true;
    d.sliding_window_size = 64;

    const RopeDescriptor control = native_rope_control(d);
    CHECK(control.scaling.kind == RopeScalingKind::None);
    CHECK(control.scaling.factor == 1.0);
    CHECK(control.rope_dim == d.rope_dim);
    CHECK(control.freq_base == d.freq_base);
    CHECK(control.layout == d.layout);
    CHECK(control.imrope == d.imrope);
    CHECK(control.sliding_window == d.sliding_window);
    CHECK(control.sliding_window_size == d.sliding_window_size);

    RopeTable control_table;
    CHECK(build_rope_table(control, 32, &control_table) == RopeStatus::Ok);
    RopeDescriptor plain = d;
    plain.scaling = RopeScaling{};
    RopeTable plain_table;
    CHECK(build_rope_table(plain, 32, &plain_table) == RopeStatus::Ok);
    CHECK(control_table.canonical_json == plain_table.canonical_json);
    CHECK(control_table.sha256 == plain_table.sha256);

    // Within the native context the control has no phase error.
    ExtrapolationDiagnostics diag;
    CHECK(diagnose_extrapolation(control, 128, &diag) == RopeStatus::Ok);
    CHECK(diag.within_native);
    CHECK(diag.phase_error_rad == 0.0);
    CHECK(diag.relative_position_bound == 1.0);
}

// ---------------------------------------------------------------------------
// Over-context policy for tables
// ---------------------------------------------------------------------------

void test_over_context_policy() {
    const RopeDescriptor d = make_descriptor(8, 10000.0, 128);
    RopeTable table;
    std::string reason;
    CHECK(build_rope_table(d, 129, &table, ContextPolicy::Reject, &reason) ==
          RopeStatus::OverContext);
    CHECK(starts_with(reason, "RED:"));

    CHECK(build_rope_table(d, 129, &table, ContextPolicy::AllowExtrapolation) ==
          RopeStatus::Ok);
    CHECK(table.n_positions == 129u);
    CHECK(table.beyond_native);
    CHECK(table.policy_note == "OK:extrapolated");
    CHECK(verify_rope_table(table));

    CHECK(build_rope_table(d, 256, &table, ContextPolicy::ClampToNative) ==
          RopeStatus::Ok);
    CHECK(table.n_positions == 128u);
    CHECK(!table.beyond_native);
    CHECK(table.policy_note == "OK:clamped");

    // Scaling raises the declared range.
    RopeDescriptor scaled = d;
    scaled.scaling.kind = RopeScalingKind::Linear;
    scaled.scaling.factor = 2.0;
    CHECK(build_rope_table(scaled, 256, &table, ContextPolicy::Reject) == RopeStatus::Ok);
    CHECK(table.beyond_native);
    CHECK(build_rope_table(scaled, 257, &table, ContextPolicy::Reject) ==
          RopeStatus::ExtrapolationExceeded);

    // Unknown native context is typed absence, not a silent pass.
    RopeDescriptor unknown = d;
    unknown.n_ctx_train = 0;
    CHECK(build_rope_table(unknown, 16, &table) == RopeStatus::Ok);
    CHECK(starts_with(table.policy_note, "NODATA:"));
}

// ---------------------------------------------------------------------------
// Context budget / admissible n_ctx
// ---------------------------------------------------------------------------

void test_context_budget() {
    const RopeDescriptor d = make_descriptor(8, 10000.0, 4096);
    ContextBudgetRequest request;
    request.descriptor = d;
    request.n_ctx_requested = 8192;

    ContextBudget budget = compute_context_budget(request);
    CHECK(budget.status == RopeStatus::OverContext);
    CHECK(starts_with(budget.reason, "RED:"));
    CHECK(budget.max_ctx_by_scaling == 4096u);
    CHECK(budget.over_native);

    request.policy = ContextPolicy::ClampToNative;
    budget = compute_context_budget(request);
    CHECK(budget.status == RopeStatus::Ok);
    CHECK(budget.n_ctx_admissible == 4096u);
    CHECK(budget.clamped);
    CHECK(budget.over_native);
    CHECK(!budget.extrapolated);

    request.policy = ContextPolicy::AllowExtrapolation;
    budget = compute_context_budget(request);
    CHECK(budget.status == RopeStatus::Ok);
    CHECK(budget.n_ctx_admissible == 8192u);
    CHECK(budget.extrapolated);

    // Linear scaling declares 2x, so 8192 is inside the declared range.
    request.descriptor.scaling.kind = RopeScalingKind::Linear;
    request.descriptor.scaling.factor = 2.0;
    request.policy = ContextPolicy::Reject;
    budget = compute_context_budget(request);
    CHECK(budget.status == RopeStatus::Ok);
    CHECK(budget.n_ctx_admissible == 8192u);
    CHECK(budget.extrapolated);

    request.n_ctx_requested = 8193;
    budget = compute_context_budget(request);
    CHECK(budget.status == RopeStatus::ExtrapolationExceeded);

    // KV-byte cap: 4 layers * 2 kv heads * 8 head dim * 2 bytes * 2 (K,V).
    request.descriptor.scaling = RopeScaling{};
    request.n_ctx_requested = 2048;
    request.kv.n_layers = 4;
    request.kv.n_kv_heads = 2;
    request.kv.head_dim = 8;
    request.kv.element_bytes = 2;
    request.kv_budget_bytes = 256u * 1000u;
    budget = compute_context_budget(request);
    CHECK(budget.kv_bytes_per_token == 256u);
    CHECK(budget.status == RopeStatus::InsufficientKvBudget);

    request.policy = ContextPolicy::ClampToNative;
    budget = compute_context_budget(request);
    CHECK(budget.status == RopeStatus::Ok);
    CHECK(budget.n_ctx_admissible == 1000u);
    CHECK(budget.kv_budget_limited);
    CHECK(budget.max_ctx_by_kv == 1000u);
    CHECK(budget.kv_bytes_used == 256000u);

    // Incomplete KV geometry is typed absence; the scaling cap still applies.
    request.kv = KvGeometry{};
    budget = compute_context_budget(request);
    CHECK(budget.status == RopeStatus::Ok);
    CHECK(budget.kv_bytes_per_token == 0u);
    CHECK(starts_with(budget.kv_note, "NODATA:"));

    // Unobserved native context and zero request are typed failures.
    request.descriptor.n_ctx_train = 0;
    budget = compute_context_budget(request);
    CHECK(budget.status == RopeStatus::MissingField);
    CHECK(starts_with(budget.reason, "NODATA:"));

    request.descriptor = d;
    request.n_ctx_requested = 0;
    budget = compute_context_budget(request);
    CHECK(budget.status == RopeStatus::InvalidArgument);
}

// ---------------------------------------------------------------------------
// Extrapolation diagnostics
// ---------------------------------------------------------------------------

void test_extrapolation_diagnostics() {
    const RopeDescriptor d = make_descriptor(8, 10000.0, 128);
    ExtrapolationDiagnostics diag;
    CHECK(diagnose_extrapolation(d, 128, &diag) == RopeStatus::Ok);
    CHECK(diag.within_native);
    CHECK(diag.within_declared_range);
    CHECK(diag.phase_error_rad == 0.0);
    CHECK(diag.relative_position_bound == 1.0);
    CHECK(diag.worst_pair == 0u);

    CHECK(diagnose_extrapolation(d, 129, &diag) == RopeStatus::OverContext);
    CHECK(starts_with(diag.reason, "RED:"));
    CHECK(!diag.admissible);

    RopeDescriptor scaled = d;
    scaled.scaling.kind = RopeScalingKind::Linear;
    scaled.scaling.factor = 2.0;
    CHECK(diagnose_extrapolation(scaled, 256, &diag) == RopeStatus::Ok);
    CHECK(diag.within_declared_range);
    CHECK(!diag.within_native);
    CHECK(diag.phase_error_rad > 0.0);
    CHECK(diag.native_inv_freq_worst > diag.scaled_inv_freq_worst);

    CHECK(diagnose_extrapolation(scaled, 257, &diag) ==
          RopeStatus::ExtrapolationExceeded);

    CHECK(diagnose_extrapolation(d, 0, &diag) == RopeStatus::PositionOutOfBounds);
    RopeDescriptor bad = d;
    bad.freq_base = std::numeric_limits<double>::quiet_NaN();
    CHECK(diagnose_extrapolation(bad, 16, &diag) == RopeStatus::NonFinite);
}

// ---------------------------------------------------------------------------
// Invalid inputs
// ---------------------------------------------------------------------------

void test_invalid_inputs() {
    auto expect_status = [](RopeDescriptor d, RopeStatus want) {
        std::string reason;
        const RopeStatus got = validate_rope_descriptor(d, &reason);
        CHECK_MSG(got == want, std::string(rope_status_name(got)));
        if (want != RopeStatus::Ok) {
            CHECK_MSG(!reason.empty() && reason != "OK", reason);
        }
    };

    RopeDescriptor d = make_descriptor();
    expect_status(d, RopeStatus::Ok);

    RopeDescriptor bad = d;
    bad.rope_dim = 0;
    expect_status(bad, RopeStatus::InvalidRopeDim);
    bad = d;
    bad.rope_dim = 7; // odd
    expect_status(bad, RopeStatus::InvalidRopeDim);
    bad = d;
    bad.rope_dim = kMaxRopeDim + 2u;
    expect_status(bad, RopeStatus::InvalidRopeDim);
    bad = d;
    bad.head_dim = 4;
    expect_status(bad, RopeStatus::InvalidRopeDim);

    bad = d;
    bad.freq_base = 0.0;
    expect_status(bad, RopeStatus::InvalidFreqBase);
    bad = d;
    bad.freq_base = 1.0; // degenerate: every frequency equal
    expect_status(bad, RopeStatus::InvalidFreqBase);
    bad = d;
    bad.freq_base = -100.0;
    expect_status(bad, RopeStatus::InvalidFreqBase);

    bad = d;
    bad.freq_base = std::numeric_limits<double>::quiet_NaN();
    expect_status(bad, RopeStatus::NonFinite);
    bad = d;
    bad.freq_base = std::numeric_limits<double>::infinity();
    expect_status(bad, RopeStatus::NonFinite);

    bad = d;
    bad.scaling.factor = std::numeric_limits<double>::quiet_NaN();
    expect_status(bad, RopeStatus::InvalidScaling);
    bad = d;
    bad.scaling.factor = 0.0;
    expect_status(bad, RopeStatus::InvalidScaling);
    bad = d;
    bad.scaling.factor = kMaxScalingFactor * 2.0;
    expect_status(bad, RopeStatus::InvalidScaling);
    bad = d;
    bad.scaling.beta_fast = 1.0; // must exceed beta_slow
    expect_status(bad, RopeStatus::InvalidScaling);
    bad = d;
    bad.scaling.extrapolation_factor = 2.0;
    expect_status(bad, RopeStatus::InvalidScaling);
    bad = d;
    bad.sliding_window = true; // window size still 0
    expect_status(bad, RopeStatus::InvalidArgument);
    bad = d;
    bad.layout = RopeLayout::HalfSplit;
    bad.imrope = true; // ImRoPE requires the adjacent layout
    expect_status(bad, RopeStatus::InvalidArgument);

    RopeTable table;
    CHECK(build_rope_table(d, 0, &table) == RopeStatus::EmptyTable);
    CHECK(build_rope_table(d, kMaxContextTokens + 1u, &table) ==
          RopeStatus::PositionOutOfBounds);
    std::vector<double> cos_row;
    std::vector<double> sin_row;
    CHECK(rope_cos_sin_at(d, kMaxContextTokens, &cos_row, &sin_row) ==
          RopeStatus::PositionOutOfBounds);

    // Bad dimensions/base are rejected before any table is produced.
    bad = d;
    bad.rope_dim = 3;
    CHECK(build_rope_table(bad, 4, &table) == RopeStatus::InvalidRopeDim);
    bad = d;
    bad.freq_base = 1.0;
    CHECK(build_rope_table(bad, 4, &table) == RopeStatus::InvalidFreqBase);
}

// ---------------------------------------------------------------------------
// Determinism and tamper detection
// ---------------------------------------------------------------------------

void test_determinism_and_tamper() {
    const RopeDescriptor d = make_descriptor(8, 10000.0, 128);
    RopeTable a;
    RopeTable b;
    CHECK(build_rope_table(d, 16, &a) == RopeStatus::Ok);
    CHECK(build_rope_table(d, 16, &b) == RopeStatus::Ok);
    CHECK(a.canonical_json == b.canonical_json);
    CHECK(a.sha256 == b.sha256);
    CHECK(a.sha256.size() == 64u);
    CHECK(verify_rope_table(a));

    RopeTable tampered = a;
    tampered.cos[3] += 0.5;
    CHECK(!verify_rope_table(tampered));
    tampered = a;
    tampered.sin[7] = -tampered.sin[7];
    CHECK(!verify_rope_table(tampered));
    tampered = a;
    tampered.sha256[0] = tampered.sha256[0] == '0' ? '1' : '0';
    CHECK(!verify_rope_table(tampered));
    tampered = a;
    tampered.n_positions -= 1u; // size mismatch
    CHECK(!verify_rope_table(tampered));
    tampered = a;
    tampered.inv_freq[0] *= 2.0;
    CHECK(!verify_rope_table(tampered));

    const RopeReceipt receipt = rope_receipt(a);
    CHECK(receipt.schema == "cyber-llama.rope-receipt.v1");
    CHECK(receipt.table_sha256 == a.sha256);
    CHECK(receipt.sha256.size() == 64u);
    CHECK(verify_rope_receipt(receipt));

    RopeReceipt bad = receipt;
    bad.table_sha256[0] = bad.table_sha256[0] == '0' ? '1' : '0';
    CHECK(!verify_rope_receipt(bad));
    bad = receipt;
    bad.canonical_json += " ";
    CHECK(!verify_rope_receipt(bad));
    bad = receipt;
    bad.n_positions += 1u;
    CHECK(!verify_rope_receipt(bad));
}

// ---------------------------------------------------------------------------
// Sliding-window boundaries
// ---------------------------------------------------------------------------

void test_sliding_window() {
    RopeDescriptor d = make_descriptor();
    d.sliding_window = true;
    d.sliding_window_size = 4;

    for (uint32_t position = 0; position < 8; ++position) {
        const AttentionWindow window =
            compute_attention_window(d, position, position + 1u, true);
        CHECK(window.valid);
        CHECK(window.window == 4u);
        CHECK(window.last_key == position);
        const uint32_t expected = std::min(position + 1u, 4u);
        CHECK(window.count == expected);
        CHECK(window.first_key == position + 1u - expected);
    }

    // Non-SWA layer gets full causal attention even when the model has SWA.
    AttentionWindow window = compute_attention_window(d, 7, 8, false);
    CHECK(window.valid);
    CHECK(window.window == 0u);
    CHECK(window.first_key == 0u);
    CHECK(window.last_key == 7u);
    CHECK(window.count == 8u);

    // Descriptor without SWA ignores the per-layer flag.
    RopeDescriptor plain = make_descriptor();
    window = compute_attention_window(plain, 7, 8, true);
    CHECK(window.valid);
    CHECK(window.count == 8u);

    // A zero window with SWA enabled is invalid, not a silent full window.
    RopeDescriptor broken = d;
    broken.sliding_window_size = 0;
    window = compute_attention_window(broken, 0, 1, true);
    CHECK(!window.valid);
    CHECK(window.count == 0u);

    // Empty cache is a valid empty window.
    window = compute_attention_window(d, 0, 0, true);
    CHECK(window.valid);
    CHECK(window.count == 0u);

    // Out-of-range positions are invalid.
    window = compute_attention_window(d, kMaxContextTokens, 1, true);
    CHECK(!window.valid);

    // Per-layer pattern switch.
    const std::string pattern = "TFTF";
    std::optional<bool> enabled = swa_layer_enabled(pattern, 0);
    CHECK(enabled.has_value() && *enabled);
    enabled = swa_layer_enabled(pattern, 1);
    CHECK(enabled.has_value() && !*enabled);
    CHECK(!swa_layer_enabled("", 0).has_value());
    CHECK(!swa_layer_enabled(pattern, 9).has_value());
    CHECK(!swa_layer_enabled("TX", 1).has_value());
}

// ---------------------------------------------------------------------------
// Model-catalog mapping
// ---------------------------------------------------------------------------

void test_catalog_mapping() {
    CatalogRopeFields fields;
    fields.n_ctx = 4096;
    fields.rope_type = "neox";
    fields.rope_freq_base = 10000.0;
    fields.rope_dim = 128;
    fields.rope_scaling = "yarn:4";
    fields.swa_window = 1024;
    fields.swa_pattern = "TFTF";
    fields.head_dim = 128;

    RopeDescriptor d;
    std::string reason;
    CHECK(descriptor_from_catalog(fields, &d, &reason) == RopeStatus::Ok);
    CHECK(reason == "OK");
    CHECK(d.rope_dim == 128u);
    CHECK(d.freq_base == 10000.0);
    CHECK(d.n_ctx_train == 4096u);
    CHECK(d.sliding_window);
    CHECK(d.sliding_window_size == 1024u);
    CHECK(d.layout == RopeLayout::HalfSplit);
    CHECK(!d.imrope);
    CHECK(d.scaling.kind == RopeScalingKind::Yarn);
    CHECK(d.scaling.factor == 4.0);

    // rope_dim falls back to head_dim when only the head width is observed.
    CatalogRopeFields fallback = fields;
    fallback.rope_dim.reset();
    fallback.head_dim = 64;
    CHECK(descriptor_from_catalog(fallback, &d, &reason) == RopeStatus::Ok);
    CHECK(d.rope_dim == 64u);

    // Missing dimensions, base or type are typed absence.
    CatalogRopeFields missing = fields;
    missing.rope_dim.reset();
    missing.head_dim.reset();
    CHECK(descriptor_from_catalog(missing, &d, &reason) == RopeStatus::MissingField);
    CHECK(starts_with(reason, "NODATA:"));
    missing = fields;
    missing.rope_freq_base.reset();
    CHECK(descriptor_from_catalog(missing, &d, &reason) == RopeStatus::MissingField);
    missing.rope_freq_base = std::numeric_limits<double>::quiet_NaN();
    CHECK(descriptor_from_catalog(missing, &d, &reason) == RopeStatus::NonFinite);
    CHECK(starts_with(reason, "RED:"));
    missing.rope_freq_base = 0.0; // catalog convention for "unobserved"
    CHECK(descriptor_from_catalog(missing, &d, &reason) == RopeStatus::MissingField);
    missing = fields;
    missing.rope_type.reset();
    CHECK(descriptor_from_catalog(missing, &d, &reason) == RopeStatus::MissingField);
    missing = fields;
    missing.rope_type = "unknown";
    CHECK(descriptor_from_catalog(missing, &d, &reason) == RopeStatus::MissingField);

    CatalogRopeFields special = fields;
    special.rope_type = "none";
    CHECK(descriptor_from_catalog(special, &d, &reason) == RopeStatus::RopeDisabled);
    CHECK(starts_with(reason, "NODATA:"));
    special.rope_type = "mrope";
    CHECK(descriptor_from_catalog(special, &d, &reason) == RopeStatus::UnsupportedRopeType);
    CHECK(starts_with(reason, "NODATA:"));
    special.rope_type = "imrope";
    CHECK(descriptor_from_catalog(special, &d, &reason) == RopeStatus::Ok);
    CHECK(d.imrope);
    CHECK(d.layout == RopeLayout::Adjacent);
    special.rope_type = "norm";
    CHECK(descriptor_from_catalog(special, &d, &reason) == RopeStatus::Ok);
    CHECK(d.layout == RopeLayout::Adjacent);

    CatalogRopeFields scaling = fields;
    scaling.rope_scaling = "bogus";
    CHECK(descriptor_from_catalog(scaling, &d, &reason) == RopeStatus::UnsupportedScaling);
    CHECK(starts_with(reason, "NODATA:"));
    scaling.rope_scaling = "linear:abc";
    CHECK(descriptor_from_catalog(scaling, &d, &reason) == RopeStatus::InvalidScaling);
    CHECK(starts_with(reason, "RED:"));
    scaling.rope_scaling = "yarn:factor=2,beta_fast=16,beta_slow=2";
    CHECK(descriptor_from_catalog(scaling, &d, &reason) == RopeStatus::Ok);
    CHECK(d.scaling.factor == 2.0);
    CHECK(d.scaling.beta_fast == 16.0);
    CHECK(d.scaling.beta_slow == 2.0);

    CatalogRopeFields pattern = fields;
    pattern.swa_pattern = "TX";
    CHECK(descriptor_from_catalog(pattern, &d, &reason) == RopeStatus::InvalidArgument);
    CHECK(starts_with(reason, "RED:"));

    // Direct tag parser.
    RopeScaling parsed;
    CHECK(parse_scaling_tag("", &parsed) == RopeStatus::Ok);
    CHECK(parsed.kind == RopeScalingKind::None);
    CHECK(parse_scaling_tag("none", &parsed) == RopeStatus::Ok);
    CHECK(parse_scaling_tag("NTK", &parsed) == RopeStatus::Ok);
    CHECK(parsed.kind == RopeScalingKind::Ntk);
    CHECK(parse_scaling_tag("dynamic", &parsed) == RopeStatus::Ok);
    CHECK(parsed.kind == RopeScalingKind::Ntk);
    CHECK(parse_scaling_tag("yarn:8", &parsed) == RopeStatus::Ok);
    CHECK(parsed.factor == 8.0);
    CHECK(parse_scaling_tag("mrope_sections:4,6", &parsed) ==
          RopeStatus::UnsupportedScaling);
    CHECK(parse_scaling_tag("linear:-2", &parsed) == RopeStatus::InvalidScaling);
    CHECK(parse_scaling_tag("yarn:factor", &parsed) == RopeStatus::InvalidScaling);
    CHECK(parse_scaling_tag("yarn:unknown_key=1", &parsed) == RopeStatus::InvalidScaling);
}

} // namespace

int main() {
    test_status_and_sha();
    test_base_frequencies_and_table();
    test_pair_layout();
    test_linear_scaling();
    test_ntk_scaling();
    test_yarn_scaling();
    test_native_control_parity();
    test_over_context_policy();
    test_context_budget();
    test_extrapolation_diagnostics();
    test_invalid_inputs();
    test_determinism_and_tamper();
    test_sliding_window();
    test_catalog_mapping();

    std::printf("test_rope_context: %d passed, %d failed\n", g_tr.passed, g_tr.failed);
    return g_tr.failed == 0 ? 0 : 1;
}
