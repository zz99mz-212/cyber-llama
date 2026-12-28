// Standalone C++17 unit test for cyber_llama::activation_patch (R222).
// Zero external test framework dependencies.
//
// SYNTHETIC / MODEL FIXTURE ONLY: the model below is a hand-written linear
// readout over named circuit cells with hand-written activations. It is NOT a
// transformer, NOT a live model evaluation, NOT a benchmark, and NOT evidence
// of production interpretability. It exists so that patching and causal-tracing
// behaviour can be checked against a known ground-truth circuit.
//
// Classical CPU scalar prototype only: no quantum algorithm or speedup.

#include "cyber_llama/activation_patch.hpp"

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

    void check(bool condition, const char * expression, const char * file,
               int line, const std::string & message = "") {
        if (condition) {
            ++passed;
        } else {
            ++failed;
            std::fprintf(stderr, "  [FAIL] %s:%d: %s%s%s\n", file, line,
                         expression, message.empty() ? "" : " -- ",
                         message.c_str());
        }
    }
};

TestRunner g_runner;

#define CHECK(expr) g_runner.check((expr), #expr, __FILE__, __LINE__)
#define CHECK_MSG(expr, msg) \
    g_runner.check((expr), #expr, __FILE__, __LINE__, (msg))

using namespace cyber_llama::activation_patch;

constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();

bool approximately(double a, double b, double tolerance = 1e-12) {
    if (!std::isfinite(a) || !std::isfinite(b)) return false;
    return std::fabs(a - b) <= tolerance;
}

std::vector<std::string> ids(std::initializer_list<const char *> list) {
    std::vector<std::string> out;
    for (const char * item : list) out.emplace_back(item);
    return out;
}

// ---------------------------------------------------------------------------
// Synthetic fixture: 4 layers x 2 heads x 3 tokens x 4 features.
// Ground-truth circuit: one excitatory cell in layer 1 and one in layer 2, and
// one inhibitory cell in layer 0. Clean score = 1.25 (label 1), corrupted
// score = -0.75 (label 0). A single circuit layer recovers to 0.25 (label 1).
// ---------------------------------------------------------------------------

struct Fixture {
    ActivationDims dims{4, 2, 3, 4};
    std::vector<CircuitCell> excitatory;
    std::vector<CircuitCell> inhibitory;
    SyntheticModelConfig config;
    ActivationTensor clean;
    ActivationTensor corrupted;
};

Fixture make_fixture() {
    Fixture f;
    f.excitatory = {{1, 0, 1, 2, 1.0}, {2, 1, 1, 3, 1.0}};
    f.inhibitory = {{0, 0, 0, 0, 0.75}};
    f.config.dims = f.dims;
    f.config.excitatory = f.excitatory;
    f.config.inhibitory = f.inhibitory;
    f.config.bias = 0.0;
    f.config.label_threshold = 0.0;
    f.config.target_label = 1;
    f.clean = make_tensor(f.dims);
    f.corrupted = make_tensor(f.dims);
    for (uint32_t layer = 0; layer < f.dims.layers; ++layer) {
        for (uint32_t head = 0; head < f.dims.heads; ++head) {
            for (uint32_t token = 0; token < f.dims.tokens; ++token) {
                for (uint32_t feature = 0; feature < f.dims.features;
                     ++feature) {
                    const double background =
                        0.001 * static_cast<double>(
                                    (layer * 7u + head * 5u + token * 3u +
                                     feature) %
                                    11u);
                    f.clean.at(layer, head, token, feature) = background;
                    f.corrupted.at(layer, head, token, feature) = background;
                }
            }
        }
    }
    for (const CircuitCell & cell : f.excitatory) {
        f.clean.at(cell.layer, cell.head, cell.token, cell.feature) = 1.0;
        f.corrupted.at(cell.layer, cell.head, cell.token, cell.feature) = 0.0;
    }
    for (const CircuitCell & cell : f.inhibitory) {
        f.clean.at(cell.layer, cell.head, cell.token, cell.feature) = 1.0;
        f.corrupted.at(cell.layer, cell.head, cell.token, cell.feature) = 1.0;
    }
    return f;
}

PatchSpec single_site(const PatchSite & site,
                      PatchMode mode = PatchMode::Overwrite) {
    PatchSpec spec;
    spec.sites.push_back(site);
    spec.mode = mode;
    return spec;
}

// ---------------------------------------------------------------------------

void test_labels_and_status_helpers() {
    CHECK(std::string(execution_class()) == "classical-cpu-deterministic");
    CHECK(std::string(scope_note()).find("quantum") != std::string::npos);
    CHECK(std::string(status_name(Status::Ok)) == "Ok");
    CHECK(std::string(status_name(Status::NoData)) == "NoData");
    CHECK(status_token(Status::Ok, "anything") == "OBSERVED");
    CHECK(status_token(Status::EmptySites, "empty-sites") ==
          "NODATA:empty-sites");
    CHECK(status_token(Status::OutOfRange, "site-range") ==
          "RED:site-range");
    CHECK(status_token(Status::RightsDenied, "") == "RED:unspecified");
    CHECK(reason_is_nodata(Status::EmptySite));
    CHECK(reason_is_nodata(Status::ZeroDirection));
    CHECK(reason_is_red(Status::RightsDenied));
    CHECK(!reason_is_red(Status::Ok));
    CHECK(!status_is_error(Status::Ok));
    CHECK(status_is_error(Status::NoData));
    CHECK(std::string(site_axis_name(SiteAxis::Position)) == "position");
    CHECK(std::string(patch_mode_name(PatchMode::Add)) == "add");
    CHECK(patch_mode_uses_source(PatchMode::Overwrite));
    CHECK(!patch_mode_uses_source(PatchMode::Mask));
    CHECK(patch_mode_uses_strength(PatchMode::Scale));
    CHECK(std::string(rights_class_name(RightsClass::UnknownQuarantine)) ==
          "unknown-quarantine");
}

void test_tensor_and_site_resolution() {
    const ActivationDims dims{2, 3, 4, 5};
    ActivationTensor tensor = make_tensor(dims);
    CHECK(tensor.positions.size() == 4u);
    CHECK(static_cast<uint64_t>(tensor.values.size()) == element_count(dims));
    CHECK(tensor.index(1, 2, 3, 4) == (((1u * 3u + 2u) * 4u + 3u) * 5u + 4u));
    std::string why;
    CHECK(validate_tensor(tensor, &why) == Status::Ok);

    std::vector<uint64_t> indices;
    CHECK(resolve_site(tensor, layer_site(1, 2), &indices, &why) ==
          Status::Ok);
    CHECK(indices.size() == 60u);  // 3 heads * 4 tokens * 5 features
    CHECK(resolve_site(tensor, head_site(1, 2), &indices, &why) ==
          Status::Ok);
    CHECK(indices.size() == 40u);  // 2 layers * 4 tokens * 5 features
    CHECK(resolve_site(tensor, token_site(2, 3), &indices, &why) ==
          Status::Ok);
    CHECK(indices.size() == 30u);  // 2 layers * 3 heads * 5 features
    CHECK(resolve_site(tensor, position_site(2, 3), &indices, &why) ==
          Status::Ok);
    CHECK(indices.size() == 30u);
    CHECK(resolve_site(tensor, feature_site(0, 5), &indices, &why) ==
          Status::Ok);
    CHECK(static_cast<uint64_t>(indices.size()) == element_count(dims));

    CHECK(resolve_site(tensor, cell_site(1, 2, 3, 4), &indices, &why) ==
          Status::Ok);
    CHECK(indices.size() == 1u);
    CHECK(indices[0] == tensor.index(1, 2, 3, 4));

    CHECK(resolve_site(tensor,
                       intersect_sites(layer_site(1, 2), head_site(2, 3)),
                       &indices, &why) == Status::Ok);
    CHECK(indices.size() == 20u);  // 1 layer * 1 head * 4 tokens * 5 features

    CHECK(resolve_site(tensor, PatchSite{}, &indices, &why) == Status::Ok);
    CHECK(static_cast<uint64_t>(indices.size()) == element_count(dims));

    CHECK(resolve_site(tensor, position_site(9, 10), &indices, &why) ==
          Status::OutOfRange);
    ActivationTensor sparse = make_tensor({1, 1, 3, 1});
    sparse.positions = {0, 2, 4};
    CHECK(resolve_site(sparse, position_site(1, 2), &indices, &why) ==
          Status::EmptySite);
    CHECK(why == "empty-site");
    CHECK(resolve_site(sparse, position_site(4, 5), &indices, &why) ==
          Status::Ok);
    CHECK(indices.size() == 1u);
    CHECK(resolve_site(tensor, feature_site(0, 6), &indices, &why) ==
          Status::OutOfRange);
    CHECK(resolve_site(tensor, feature_site(3, 3), &indices, &why) ==
          Status::OutOfRange);

    SiteAxis axis = SiteAxis::Layer;
    CHECK(site_is_single_axis(head_site(0, 1), &axis));
    CHECK(axis == SiteAxis::Head);
    CHECK(!site_is_single_axis(
        intersect_sites(layer_site(0, 1), head_site(0, 1)), &axis));

    ActivationTensor broken = tensor;
    broken.positions.pop_back();
    CHECK(validate_tensor(broken, &why) == Status::ShapeMismatch);
    broken = tensor;
    broken.values.pop_back();
    CHECK(validate_tensor(broken, &why) == Status::ShapeMismatch);
    broken = tensor;
    broken.values[0] = kNaN;
    CHECK(validate_tensor(broken, &why) == Status::NonFinite);
    ActivationTensor empty;
    CHECK(validate_tensor(empty, &why) == Status::ShapeMismatch);
}

void test_synthetic_model() {
    const Fixture f = make_fixture();
    const SyntheticCircuitModel model(f.config);
    std::string why;
    CHECK(model.validate(&why) == Status::Ok);
    const Outcome clean = model.evaluate(f.clean);
    CHECK(clean.valid);
    CHECK(approximately(clean.score, 1.25));
    CHECK(clean.label == 1);
    const Outcome corrupted = model.evaluate(f.corrupted);
    CHECK(corrupted.valid);
    CHECK(approximately(corrupted.score, -0.75));
    CHECK(corrupted.label == 0);
    const ActivationTensor wrongDims = make_tensor({1, 1, 1, 1});
    CHECK(!model.evaluate(wrongDims).valid);

    SyntheticModelConfig bad = f.config;
    bad.excitatory[0].layer = 99;
    const SyntheticCircuitModel badModel(bad);
    CHECK(badModel.validate(&why) == Status::ModelInvalid);
    CHECK(why == "cell-out-of-range");
}

void test_self_patch_identity() {
    const Fixture f = make_fixture();
    const PatchSpec spec = single_site(layer_site(1, 2));
    const PatchResult result = apply_patch(f.corrupted, f.corrupted, spec);
    CHECK(result.status == Status::Ok);
    CHECK(result.reason == "applied");
    CHECK(result.stats.changed_elements == 0u);
    CHECK(result.stats.max_abs_delta == 0.0);
    CHECK(result.stats.l2_delta == 0.0);
    CHECK(result.patched.values == f.corrupted.values);
    CHECK(result.patched_sha256 == result.source_sha256);
    CHECK(result.source_sha256 == tensor_sha256(f.corrupted));
    CHECK(is_sha256_hex(result.receipt_sha256));
    CHECK(verify_receipt(result.canonical_json, result.receipt_sha256));
    CHECK(verify_patch_result(f.corrupted, f.corrupted, spec, {}, {}, result) ==
          Status::Ok);

    const SyntheticCircuitModel model(f.config);
    const PatchEvaluation evaluation =
        evaluate_patch(model, f.clean, f.corrupted, spec);
    CHECK(evaluation.status == Status::Ok);
    CHECK(evaluation.self_control.metrics.valid);
    CHECK(evaluation.self_control.metrics.no_change);
    CHECK(evaluation.self_control.metrics.identical_to_corrupted);
    CHECK(approximately(evaluation.self_control.metrics.recovery, 0.0));
}

void test_patching_implicated_layer() {
    const Fixture f = make_fixture();
    const SyntheticCircuitModel model(f.config);

    const PatchEvaluation circuit =
        evaluate_patch(model, f.clean, f.corrupted, single_site(layer_site(1, 2)));
    CHECK(circuit.status == Status::Ok);
    CHECK(circuit.metrics.valid);
    CHECK(circuit.metrics.outcome_restored);
    CHECK(approximately(circuit.metrics.recovery, 0.5));
    CHECK(!circuit.metrics.no_change);
    CHECK(circuit.metrics.clean_label == 1);
    CHECK(circuit.metrics.corrupted_label == 0);
    CHECK(circuit.metrics.patched_label == 1);

    const PatchEvaluation irrelevant = evaluate_patch(
        model, f.clean, f.corrupted, single_site(layer_site(3, 4)));
    CHECK(irrelevant.status == Status::Ok);
    CHECK(irrelevant.metrics.no_change);
    CHECK(!irrelevant.metrics.outcome_restored);
    CHECK(approximately(irrelevant.metrics.recovery, 0.0));

    // Layer 0 holds the inhibitory cell, but the corrupted run already carries
    // it, so patching layer 0 changes nothing.
    const PatchEvaluation inhibitory =
        evaluate_patch(model, f.clean, f.corrupted, single_site(layer_site(0, 1)));
    CHECK(inhibitory.metrics.no_change);
}

void test_matched_controls() {
    const Fixture f = make_fixture();
    const SyntheticCircuitModel model(f.config);
    const PatchSpec spec = single_site(layer_site(1, 2));
    const PatchEvaluation evaluation =
        evaluate_patch(model, f.clean, f.corrupted, spec);
    CHECK(evaluation.status == Status::Ok);

    CHECK(evaluation.random_control.result.status == Status::Ok);
    CHECK(evaluation.random_control.metrics.valid);
    CHECK(evaluation.random_control.result.stats.touched_elements ==
          evaluation.patch.stats.touched_elements);
    CHECK(evaluation.random_control.metrics.recovery <=
          evaluation.metrics.recovery + 1e-12);

    CHECK(evaluation.shuffled_control.result.status == Status::Ok);
    CHECK(evaluation.shuffled_control.metrics.valid);
    CHECK(evaluation.shuffled_control.result.stats.touched_elements ==
          evaluation.patch.stats.touched_elements);
    CHECK(evaluation.shuffled_control.metrics.recovery <
          evaluation.metrics.recovery - 0.2);

    // Same seed -> bit-identical controls; the deterministic executor repeats.
    const PatchEvaluation again =
        evaluate_patch(model, f.clean, f.corrupted, spec);
    CHECK(again.random_control.result.receipt_sha256 ==
          evaluation.random_control.result.receipt_sha256);
    CHECK(again.shuffled_control.result.receipt_sha256 ==
          evaluation.shuffled_control.result.receipt_sha256);

    // Controls can be disabled: their receipts are then typed absence.
    PatchConfig noControls;
    noControls.run_controls = false;
    const PatchEvaluation bare =
        evaluate_patch(model, f.clean, f.corrupted, spec, noControls);
    CHECK(bare.random_control.result.status == Status::NoData);
    CHECK(bare.self_control.result.status == Status::Ok);
}

void test_multi_site_composition_and_restore() {
    const Fixture f = make_fixture();
    const SyntheticCircuitModel model(f.config);
    PatchSpec spec;
    spec.sites = {layer_site(2, 3), layer_site(1, 2)};  // deliberately unsorted
    const PatchEvaluation evaluation =
        evaluate_patch(model, f.clean, f.corrupted, spec);
    CHECK(evaluation.status == Status::Ok);
    CHECK(approximately(evaluation.metrics.recovery, 1.0));
    CHECK(evaluation.metrics.outcome_restored);
    CHECK(evaluation.patch.stats.touched_elements == 48u);
    CHECK(evaluation.patch.stats.layer_count == 2u);

    PatchSpec reversed;
    reversed.sites = {layer_site(1, 2), layer_site(2, 3)};
    const PatchResult a = apply_patch(f.corrupted, f.clean, spec);
    const PatchResult b = apply_patch(f.corrupted, f.clean, reversed);
    CHECK(a.status == Status::Ok);
    CHECK(a.receipt_sha256 == b.receipt_sha256);
    CHECK(a.patched_sha256 == b.patched_sha256);

    ActivationTensor target = f.corrupted;
    {
        ScopedTensorRestore guard(target);
        target = evaluation.patch.patched;
        CHECK(target.values != f.corrupted.values);
        CHECK(guard.active());
    }
    CHECK(target.values == f.corrupted.values);

    {
        ScopedTensorRestore guard(target);
        target = evaluation.patch.patched;
        guard.commit();
        CHECK(!guard.active());
    }
    CHECK(target.values == evaluation.patch.patched.values);
}

void test_patch_modes() {
    const ActivationDims dims{1, 1, 1, 4};
    ActivationTensor clean = make_tensor(dims);
    clean.values = {1.0, 2.0, 3.0, 4.0};
    ActivationTensor source = make_tensor(dims);
    source.values = {10.0, 20.0, 30.0, 40.0};
    PatchSpec spec;
    spec.sites.push_back(feature_site(0, 2));

    spec.mode = PatchMode::Overwrite;
    PatchResult result = apply_patch(clean, source, spec);
    CHECK(result.status == Status::Ok);
    CHECK(result.patched.values[0] == 10.0);
    CHECK(result.patched.values[1] == 20.0);
    CHECK(result.patched.values[2] == 3.0);
    CHECK(result.patched.values[3] == 4.0);

    spec.mode = PatchMode::Mask;
    result = apply_patch(clean, source, spec);
    CHECK(result.patched.values[0] == 0.0);
    CHECK(result.patched.values[1] == 0.0);
    CHECK(result.patched.values[2] == 3.0);

    spec.mode = PatchMode::Add;
    spec.strength = 0.5;
    result = apply_patch(clean, source, spec);
    CHECK(result.patched.values[0] == 5.5);
    CHECK(result.patched.values[1] == 11.0);
    CHECK(result.patched.values[2] == 3.0);

    spec.mode = PatchMode::Scale;
    spec.strength = 2.0;
    result = apply_patch(clean, source, spec);
    CHECK(result.patched.values[0] == 2.0);
    CHECK(result.patched.values[1] == 4.0);
    CHECK(result.patched.values[2] == 3.0);
    CHECK(result.stats.changed_elements == 2u);
}

void test_bandwidth_and_sparsity_bounds() {
    const ActivationDims dims{2, 1, 1, 4};  // 8 elements
    ActivationTensor base = make_tensor(dims);
    ActivationTensor source = make_tensor(dims);
    for (size_t i = 0; i < source.values.size(); ++i) {
        base.values[i] = static_cast<double>(i);
        source.values[i] = 100.0 + static_cast<double>(i);
    }
    const PatchSpec spec = single_site(layer_site(0, 1));  // 4 elements

    PatchConfig config;
    config.max_elements = 3;
    PatchResult result = apply_patch(base, source, spec, config);
    CHECK(result.status == Status::BandwidthExceeded);
    CHECK(result.reason == "element-budget");
    CHECK(result.patched.values == base.values);  // no partial writes

    config = PatchConfig{};
    config.max_fraction = 0.4;
    result = apply_patch(base, source, spec, config);
    CHECK(result.status == Status::BandwidthExceeded);
    CHECK(result.reason == "fraction-budget");

    config = PatchConfig{};
    config.max_fraction = 0.5;
    result = apply_patch(base, source, spec, config);
    CHECK(result.status == Status::Ok);
    CHECK(approximately(result.stats.touched_fraction, 0.5));

    config = PatchConfig{};
    config.max_sites = 1;
    PatchSpec twoSites;
    twoSites.sites = {layer_site(0, 1), layer_site(1, 2)};
    result = apply_patch(base, source, twoSites, config);
    CHECK(result.status == Status::BandwidthExceeded);
    CHECK(result.reason == "site-budget");

    config = PatchConfig{};
    config.max_sites = 0;
    result = apply_patch(base, source, spec, config);
    CHECK(result.status == Status::InvalidConfig);
    CHECK(result.reason == "max-sites");
}

void test_guards() {
    const Fixture f = make_fixture();
    const ActivationTensor base = f.corrupted;
    const ActivationTensor source = f.clean;

    PatchSpec empty;
    PatchResult result = apply_patch(base, source, empty);
    CHECK(result.status == Status::EmptySites);
    CHECK(result.reason == "empty-sites");
    CHECK(status_token(result.status, result.reason) == "NODATA:empty-sites");
    CHECK(result.patched.values == base.values);

    result = apply_patch(base, source, single_site(feature_site(0, 99)));
    CHECK(result.status == Status::OutOfRange);
    CHECK(result.reason == "site-range");

    const ActivationTensor wrongShape = make_tensor({2, 2, 2, 2});
    result = apply_patch(base, wrongShape, single_site(layer_site(1, 2)));
    CHECK(result.status == Status::ShapeMismatch);
    CHECK(result.reason == "dims-mismatch");

    ActivationTensor badSource = source;
    badSource.values[0] = kNaN;
    result = apply_patch(base, badSource, single_site(layer_site(1, 2)));
    CHECK(result.status == Status::NonFinite);
    CHECK(result.reason == "non-finite-value");

    badSource = source;
    badSource.positions[0] = 7;
    result = apply_patch(base, badSource, single_site(layer_site(1, 2)));
    CHECK(result.status == Status::ShapeMismatch);
    CHECK(result.reason == "positions-mismatch");

    PatchSpec overlap;
    overlap.sites = {layer_site(1, 2), layer_site(1, 2)};
    result = apply_patch(base, source, overlap);
    CHECK(result.status == Status::OverlappingSites);
    CHECK(result.reason == "overlapping-sites");
    PatchConfig allow;
    allow.allow_overlap = true;
    result = apply_patch(base, source, overlap, allow);
    CHECK(result.status == Status::Ok);
    CHECK(result.stats.touched_elements == 24u);

    PatchSpec scale = single_site(layer_site(1, 2), PatchMode::Scale);
    scale.strength = -1.0;
    result = apply_patch(base, source, scale);
    CHECK(result.status == Status::InvalidConfig);
    CHECK(result.reason == "scale-negative");
    scale.strength = kNaN;
    result = apply_patch(base, source, scale);
    CHECK(result.status == Status::InvalidConfig);
    CHECK(result.reason == "strength-non-finite");

    PatchConfig badConfig;
    badConfig.max_fraction = kNaN;
    result = apply_patch(base, source, single_site(layer_site(1, 2)),
                         badConfig);
    CHECK(result.status == Status::InvalidConfig);

    ActivationTensor broken = base;
    broken.values.pop_back();
    result = apply_patch(broken, source, single_site(layer_site(1, 2)));
    CHECK(result.status == Status::ShapeMismatch);
    CHECK(result.reason == "values-size");

    result = apply_patch(base, source, single_site(PatchSite{}));
    CHECK(result.status == Status::Ok);  // whole-tensor site
    CHECK(result.stats.touched_elements == 96u);
}

void test_rights_and_audit() {
    const Fixture f = make_fixture();
    const PatchSpec spec = single_site(layer_site(1, 2));

    RightsContext denied;
    denied.material = RightsClass::UnknownQuarantine;
    denied.max_export = RightsClass::UnknownQuarantine;
    PatchResult result = apply_patch(f.corrupted, f.clean, spec, {}, denied);
    CHECK(result.status == Status::RightsDenied);
    CHECK(result.reason == "rights-quarantine");
    CHECK(result.patched.values == f.corrupted.values);
    CHECK(result.audit.size() == 1u);
    CHECK(result.audit[0].operation == "rights");
    CHECK(result.audit[0].outcome == "denied");
    CHECK(verify_patch_result(f.corrupted, f.clean, spec, {}, denied,
                              apply_patch(f.corrupted, f.clean, spec, {},
                                          RightsContext{})) != Status::Ok);

    RightsContext exportDenied;
    exportDenied.material = RightsClass::Internal;
    exportDenied.max_export = RightsClass::Public;
    result = apply_patch(f.corrupted, f.clean, spec, {}, exportDenied);
    CHECK(result.status == Status::RightsDenied);
    CHECK(result.reason == "rights-export");

    RightsContext noPrincipal;
    noPrincipal.principal = "";
    result = apply_patch(f.corrupted, f.clean, spec, {}, noPrincipal);
    CHECK(result.status == Status::RightsDenied);
    CHECK(result.reason == "rights-principal");

    RightsContext allowed;
    allowed.material = RightsClass::Public;
    allowed.max_export = RightsClass::Public;
    result = apply_patch(f.corrupted, f.clean, spec, {}, allowed);
    CHECK(result.status == Status::Ok);
    CHECK(result.audit.size() == 2u);
    CHECK(result.audit[0].operation == "rights");
    CHECK(result.audit[0].outcome == "granted");
    CHECK(result.audit[1].operation == "patch");
    CHECK(result.audit[1].outcome == "ok");
    CHECK(result.audit_sha256 == audit_log_sha256(result.audit));
    CHECK(verify_patch_result(f.corrupted, f.clean, spec, {}, allowed,
                              result) == Status::Ok);

    // Audit can be suppressed; the digest then seals an empty log.
    RightsContext silent = allowed;
    silent.audit = false;
    result = apply_patch(f.corrupted, f.clean, spec, {}, silent);
    CHECK(result.status == Status::Ok);
    CHECK(result.audit.empty());
    CHECK(result.audit_sha256 == audit_log_sha256({}));
}

void test_receipt_determinism_and_tamper() {
    const Fixture f = make_fixture();
    const PatchSpec spec = single_site(layer_site(1, 2));
    const PatchResult a = apply_patch(f.corrupted, f.clean, spec);
    const PatchResult b = apply_patch(f.corrupted, f.clean, spec);
    CHECK(a.receipt_sha256 == b.receipt_sha256);
    CHECK(a.patched_sha256 == b.patched_sha256);
    CHECK(is_sha256_hex(a.receipt_sha256));
    CHECK(verify_receipt(a.canonical_json, a.receipt_sha256));
    CHECK(!verify_receipt(a.canonical_json, std::string(64, '0')));
    CHECK(!verify_receipt("{}", a.receipt_sha256));
    CHECK(verify_patch_result(f.corrupted, f.clean, spec, {}, {}, a) ==
          Status::Ok);

    PatchResult tampered = a;
    tampered.patched.values[0] += 1.0;
    std::string why;
    CHECK(verify_patch_result(f.corrupted, f.clean, spec, {}, {}, tampered,
                              &why) != Status::Ok);
    CHECK(why == "patched-tensor");

    tampered = a;
    tampered.receipt_sha256 = std::string(64, 'a');
    CHECK(verify_patch_result(f.corrupted, f.clean, spec, {}, {}, tampered) !=
          Status::Ok);

    tampered = a;
    tampered.canonical_json += " ";
    CHECK(verify_patch_result(f.corrupted, f.clean, spec, {}, {}, tampered) !=
          Status::Ok);

    tampered = a;
    tampered.stats.changed_elements += 1;
    CHECK(verify_patch_result(f.corrupted, f.clean, spec, {}, {}, tampered,
                              &why) != Status::Ok);
    CHECK(why == "stats");

    const PatchResult masked =
        apply_patch(f.corrupted, f.clean,
                    single_site(layer_site(1, 2), PatchMode::Mask));
    CHECK(masked.receipt_sha256 != a.receipt_sha256);
}

void test_steering_plan() {
    const ActivationDims dims{1, 1, 1, 2};
    ActivationTensor clean = make_tensor(dims);
    clean.values = {1.0, 2.0};
    ActivationTensor direction = make_tensor(dims);
    direction.values = {3.0, 4.0};

    SteeringSpec steering;
    steering.sites.push_back(feature_site(0, 2));
    steering.magnitude = 2.0;
    steering.unit_normalize = true;
    SteeringPlan plan = plan_steering(clean, direction, steering);
    CHECK(plan.status == Status::Ok);
    CHECK(plan.reason == "planned");
    CHECK(approximately(plan.direction_l2, 5.0));
    CHECK(plan.patch.mode == PatchMode::Add);
    CHECK(plan.patch.strength == 1.0);
    CHECK(plan.touched_elements == 2u);
    CHECK(approximately(plan.source.values[0], 2.2));
    CHECK(approximately(plan.source.values[1], 3.6));

    const PatchResult executed = apply_patch(clean, plan.source, plan.patch);
    CHECK(executed.status == Status::Ok);
    CHECK(approximately(executed.patched.values[0], 2.2));
    CHECK(approximately(executed.patched.values[1], 3.6));

    ActivationTensor zeroDirection = make_tensor(dims);
    const SteeringPlan absent =
        plan_steering(clean, zeroDirection, steering);
    CHECK(absent.status == Status::ZeroDirection);
    CHECK(status_token(absent.status, absent.reason) ==
          "NODATA:zero-direction");

    steering.unit_normalize = false;
    steering.magnitude = 1.0;
    plan = plan_steering(clean, direction, steering);
    CHECK(plan.status == Status::Ok);
    CHECK(approximately(plan.source.values[0], 4.0));
    CHECK(approximately(plan.source.values[1], 6.0));

    steering.magnitude = 1000.0;
    plan = plan_steering(clean, direction, steering);
    CHECK(plan.status == Status::InvalidConfig);
    CHECK(plan.reason == "magnitude-range");

    SteeringSpec empty;
    plan = plan_steering(clean, direction, empty);
    CHECK(plan.status == Status::EmptySites);
}

void test_causal_trace_ranks_true_path() {
    const Fixture f = make_fixture();
    const SyntheticCircuitModel model(f.config);
    PathGraph graph;
    graph.nodes = {
        {"source", 0, 0, false}, {"L0", 0, 0, false},
        {"L1", 1, 0, false},     {"L2", 2, 0, false},
        {"L3", 3, 0, false},     {"sink", 0, 0, false},
    };
    graph.source = 0;
    graph.sink = 5;
    graph.edges = {{0, 1}, {0, 2}, {1, 5}, {2, 3}, {2, 5}, {3, 5}};

    const TraceReport report =
        trace_paths(model, f.clean, f.corrupted, graph);
    CHECK(report.status == Status::Ok);
    CHECK(report.reason == "traced");
    CHECK(report.effects.size() == 6u);
    CHECK(report.edge_count == 6u);
    CHECK(approximately(report.effects[2].recovery, 0.5));
    CHECK(approximately(report.effects[3].recovery, 0.5));
    CHECK(approximately(report.effects[1].recovery, 0.0));
    CHECK(report.effects[2].outcome_restored);
    CHECK(report.effects[1].no_change);

    CHECK(report.ranked.size() == 3u);
    if (report.ranked.size() == 3u) {
        CHECK(report.ranked[0].node_ids ==
              ids({"source", "L1", "L2", "sink"}));
        CHECK(approximately(report.ranked[0].score, 1.0));
        CHECK(report.ranked[1].node_ids == ids({"source", "L1", "sink"}));
        CHECK(approximately(report.ranked[1].score, 0.5));
        CHECK(report.ranked[2].node_ids == ids({"source", "L0", "sink"}));
        CHECK(approximately(report.ranked[2].score, 0.0));
    }
    CHECK(verify_trace_receipt(report));
    TraceReport tamperedTrace = report;
    tamperedTrace.canonical_json += " ";
    CHECK(!verify_trace_receipt(tamperedTrace));
    tamperedTrace = report;
    tamperedTrace.receipt_sha256 = std::string(64, '0');
    CHECK(!verify_trace_receipt(tamperedTrace));

    const TraceReport again =
        trace_paths(model, f.clean, f.corrupted, graph);
    CHECK(again.receipt_sha256 == report.receipt_sha256);

    // Depth bound truncates the four-node true path.
    TraceConfig shallow;
    shallow.max_depth = 3;
    const TraceReport bounded =
        trace_paths(model, f.clean, f.corrupted, graph, shallow);
    CHECK(bounded.truncated);
    CHECK(bounded.ranked.size() == 2u);
    if (bounded.ranked.size() == 2u) {
        CHECK(bounded.ranked[0].node_ids == ids({"source", "L1", "sink"}));
    }
}

void test_head_scoped_trace() {
    const Fixture f = make_fixture();
    const SyntheticCircuitModel model(f.config);
    PathGraph graph;
    graph.nodes = {
        {"source", 0, 0, false},
        {"L1H0", 1, 0, true},
        {"L1H1", 1, 1, true},
        {"sink", 0, 0, false},
    };
    graph.source = 0;
    graph.sink = 3;
    graph.edges = {{0, 1}, {0, 2}, {1, 3}, {2, 3}};
    const TraceReport report =
        trace_paths(model, f.clean, f.corrupted, graph);
    CHECK(report.status == Status::Ok);
    CHECK(approximately(report.effects[1].recovery, 0.5));
    CHECK(approximately(report.effects[2].recovery, 0.0));
    CHECK(report.ranked.size() == 2u);
    if (report.ranked.size() == 2u) {
        CHECK(report.ranked[0].node_ids == ids({"source", "L1H0", "sink"}));
        CHECK(report.ranked[1].node_ids == ids({"source", "L1H1", "sink"}));
    }
}

void test_trace_guards() {
    const Fixture f = make_fixture();
    const SyntheticCircuitModel model(f.config);
    PathGraph graph;
    graph.nodes = {{"source", 0, 0, false}, {"L1", 1, 0, false},
                   {"sink", 0, 0, false}};
    graph.source = 0;
    graph.sink = 2;
    graph.edges = {{0, 1}, {1, 2}};
    CHECK(trace_paths(model, f.clean, f.corrupted, graph).status ==
          Status::Ok);

    PathGraph empty;
    TraceReport report = trace_paths(model, f.clean, f.corrupted, empty);
    CHECK(report.status == Status::InvalidArgument);
    CHECK(report.reason == "graph-empty");

    PathGraph bad = graph;
    bad.sink = 99;
    report = trace_paths(model, f.clean, f.corrupted, bad);
    CHECK(report.status == Status::InvalidArgument);
    CHECK(report.reason == "graph-endpoints");

    bad = graph;
    bad.edges.push_back({1, 1});
    report = trace_paths(model, f.clean, f.corrupted, bad);
    CHECK(report.status == Status::InvalidArgument);
    CHECK(report.reason == "edge-self-loop");

    bad = graph;
    bad.nodes[1].id = "source";
    report = trace_paths(model, f.clean, f.corrupted, bad);
    CHECK(report.status == Status::InvalidArgument);
    CHECK(report.reason == "node-id-duplicate");

    bad = graph;
    bad.edges.push_back({0, 1});
    report = trace_paths(model, f.clean, f.corrupted, bad);
    CHECK(report.status == Status::InvalidArgument);
    CHECK(report.reason == "edge-duplicate");

    bad = graph;
    bad.nodes[1].layer = 99;
    report = trace_paths(model, f.clean, f.corrupted, bad);
    CHECK(report.status == Status::OutOfRange);
    CHECK(report.reason == "node-range");

    TraceConfig badConfig;
    badConfig.max_paths = 0;
    report = trace_paths(model, f.clean, f.corrupted, graph, badConfig);
    CHECK(report.status == Status::InvalidConfig);
    CHECK(report.reason == "max-paths");

    RightsContext denied;
    denied.material = RightsClass::UnknownQuarantine;
    report = trace_paths(model, f.clean, f.corrupted, graph, {}, denied);
    CHECK(report.status == Status::RightsDenied);
    CHECK(report.reason == "rights-quarantine");
    CHECK(report.ranked.empty());
}

void test_audit_helpers() {
    AuditEntry entry;
    entry.operation = "patch";
    entry.subject = "subject";
    entry.rights = RightsClass::Internal;
    entry.outcome = "ok";
    entry.digest = audit_entry_digest(entry);
    CHECK(is_sha256_hex(entry.digest));
    CHECK(audit_entry_digest(entry) == entry.digest);
    const std::vector<AuditEntry> one{entry};
    const std::vector<AuditEntry> two{entry, entry};
    CHECK(audit_log_sha256(one) != audit_log_sha256(two));
    CHECK(audit_log_sha256(one) == audit_log_sha256(one));
    AuditEntry changed = entry;
    changed.outcome = "rejected";
    CHECK(audit_entry_digest(changed) != entry.digest);
}

}  // namespace

int main() {
    std::fprintf(stdout,
                 "R222 activation patching / causal tracing unit test "
                 "(synthetic circuit fixture, classical CPU, no quantum)\n");
    test_labels_and_status_helpers();
    test_tensor_and_site_resolution();
    test_synthetic_model();
    test_self_patch_identity();
    test_patching_implicated_layer();
    test_matched_controls();
    test_multi_site_composition_and_restore();
    test_patch_modes();
    test_bandwidth_and_sparsity_bounds();
    test_guards();
    test_rights_and_audit();
    test_receipt_determinism_and_tamper();
    test_steering_plan();
    test_causal_trace_ranks_true_path();
    test_head_scoped_trace();
    test_trace_guards();
    test_audit_helpers();
    std::fprintf(stdout, "checks: %d passed, %d failed\n", g_runner.passed,
                 g_runner.failed);
    return g_runner.failed == 0 ? 0 : 1;
}
