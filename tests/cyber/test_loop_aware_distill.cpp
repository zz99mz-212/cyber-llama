// SPDX-License-Identifier: MIT
// Provenance-Declaration: cyber-llama fork addition (commit 128a487c7, module loop_aware_distill; rights MIT-llama-fork; base LICENSE MIT, NOTICE.cyber.md).
// Origin: original-invention (W13 loop-aware training/distillation objective and BPTT trainer).
// Clean-room: authored for cyber-llama from published algorithms, standard mathematics, public specifications and concept-level design notes; no third-party or sibling-repository code copied (NOTICE.cyber.md section 2).
// Provenance note: author declaration observed on disk; not an independent legal attestation.
// Standalone C++17 test for cyber_llama::loop_distill (W13).
//
// The bounded attractor fixture is synthetic; the workspace adapter test uses
// metadata-only TaskRecord values. This is a real (small) training path with
// exact analytic gradients, but it is NOT a 1.2B model training run and makes
// no production model-quality claim.
//
// Classical CPU arithmetic only: no GPU, no quantum mechanism or speedup.

#include "cyber_llama/loop_aware_distill.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

namespace {

// Minimal strict-enough JSON validator (objects, arrays, strings, numbers,
// true/false/null) used to prove the receipts parse outside our own writer.
struct JsonCheck {
    const std::string & text;
    std::size_t index = 0;

    void ws() {
        while (index < text.size() &&
               (text[index] == ' ' || text[index] == '\n' || text[index] == '\r' ||
                text[index] == '\t')) {
            ++index;
        }
    }
    bool literal(const char * word) {
        const std::size_t n = std::strlen(word);
        if (text.compare(index, n, word) != 0) return false;
        index += n;
        return true;
    }
    bool str() {
        if (index >= text.size() || text[index] != '"') return false;
        ++index;
        while (index < text.size()) {
            const char c = text[index++];
            if (c == '"') return true;
            if (c == '\\') {
                if (index >= text.size()) return false;
                const char escaped = text[index++];
                if (escaped == 'u') {
                    for (int k = 0; k < 4; ++k) {
                        if (index >= text.size()) return false;
                        const char h = text[index++];
                        const bool hex = (h >= '0' && h <= '9') || (h >= 'a' && h <= 'f') ||
                                         (h >= 'A' && h <= 'F');
                        if (!hex) return false;
                    }
                } else if (std::strchr("\"\\/bfnrt", escaped) == nullptr) {
                    return false;
                }
            } else if (static_cast<unsigned char>(c) < 0x20u) {
                return false;
            }
        }
        return false;
    }
    bool number() {
        const std::size_t begin = index;
        if (index < text.size() && text[index] == '-') ++index;
        while (index < text.size() && text[index] >= '0' && text[index] <= '9') ++index;
        if (index < text.size() && text[index] == '.') {
            ++index;
            while (index < text.size() && text[index] >= '0' && text[index] <= '9') ++index;
        }
        if (index < text.size() && (text[index] == 'e' || text[index] == 'E')) {
            ++index;
            if (index < text.size() && (text[index] == '+' || text[index] == '-')) ++index;
            while (index < text.size() && text[index] >= '0' && text[index] <= '9') ++index;
        }
        return index > begin;
    }
    bool value() {
        ws();
        if (index >= text.size()) return false;
        switch (text[index]) {
            case '{': return object();
            case '[': return array();
            case '"': return str();
            case 't': return literal("true");
            case 'f': return literal("false");
            case 'n': return literal("null");
            default: return number();
        }
    }
    bool object() {
        ++index;  // {
        ws();
        if (index < text.size() && text[index] == '}') { ++index; return true; }
        while (true) {
            ws();
            if (!str()) return false;
            ws();
            if (index >= text.size() || text[index] != ':') return false;
            ++index;
            if (!value()) return false;
            ws();
            if (index < text.size() && text[index] == ',') { ++index; continue; }
            if (index < text.size() && text[index] == '}') { ++index; return true; }
            return false;
        }
    }
    bool array() {
        ++index;  // [
        ws();
        if (index < text.size() && text[index] == ']') { ++index; return true; }
        while (true) {
            if (!value()) return false;
            ws();
            if (index < text.size() && text[index] == ',') { ++index; continue; }
            if (index < text.size() && text[index] == ']') { ++index; return true; }
            return false;
        }
    }
};

bool json_valid(const std::string & text) {
    JsonCheck check{text};
    if (!check.value()) return false;
    check.ws();
    return check.index == text.size();
}

std::string read_file(const std::string & path) {
    std::ifstream stream(path, std::ios::binary);
    std::ostringstream buffer;
    buffer << stream.rdbuf();
    return buffer.str();
}

uint64_t splitmix64_local(uint64_t & state) {
    state += 0x9e3779b97f4a7c15ULL;
    uint64_t z = state;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

struct TestRunner {
    int passed = 0;
    int failed = 0;

    void check(bool condition, const char * expression, const char * file,
               int line, const std::string & message = "") {
        if (condition) {
            ++passed;
        } else {
            ++failed;
            std::fprintf(stderr, "  [FAIL] %s:%d: %s%s%s\n", file, line, expression,
                         message.empty() ? "" : " -- ", message.c_str());
        }
    }
};

TestRunner g_runner;

#define CHECK(expr) g_runner.check((expr), #expr, __FILE__, __LINE__)
#define CHECK_MSG(expr, msg) g_runner.check((expr), #expr, __FILE__, __LINE__, (msg))

using namespace cyber_llama::loop_distill;
namespace distill = cyber_llama::distill;
namespace loop_adapter = cyber_llama::loop_adapter;

bool close(double a, double b, double rel, double abs_eps) {
    if (!std::isfinite(a) || !std::isfinite(b)) return false;
    return std::fabs(a - b) <= abs_eps + rel * std::max(std::fabs(a), std::fabs(b));
}

// ---------------------------------------------------------------------------
// Fixtures
// ---------------------------------------------------------------------------

distill::TaskRecord make_record(const std::string & id, const std::string & rights,
                                distill::SplitKind split, const std::string & group,
                                const std::string & prompt = "alpha beta gamma",
                                const std::string & expected = "behavior: do the thing") {
    distill::TaskRecord record;
    record.record_id = id;
    record.source_id = "src-" + id;
    record.rel_path = "dir/file-" + id + ".txt";
    record.split = split;
    record.group = group;
    record.prompt = prompt;
    record.expected_behavior = expected;
    record.license_id = rights;
    record.rights_basis = rights;
    record.content_sha256 = sha256_hex("content-" + id);
    record.provenance_sha256 = sha256_hex("prov-" + id);
    return record;
}

uint32_t label_from_record(const distill::TaskRecord & record) {
    // Deterministic stand-in labeler for the adapter test only.
    const std::string digest = sha256_hex(record.record_id);
    return static_cast<uint32_t>(digest[0] % 3);
}

Dataset make_loop_dataset(uint32_t dim, uint32_t classes, uint32_t per_class,
                          uint32_t eval_per_class, uint64_t seed) {
    Dataset dataset;
    dataset.dataset_id = "unit-fixture";
    dataset.feature_dim = dim;
    dataset.num_classes = classes;
    uint64_t state = seed;
    auto next = [&state] { return splitmix64_local(state); };
    for (uint32_t c = 0; c < classes; ++c) {
        for (uint32_t i = 0; i < per_class + eval_per_class; ++i) {
            Example example;
            example.split = i < per_class ? "train" : "eval";
            example.example_id = "ex-" + std::to_string(c) + "-" + std::to_string(i);
            example.group = "g-" + std::to_string(c) + "-" + example.split;
            example.label = c;
            example.rights = distill::RightsBasis::OperatorOwned;
            example.features.resize(dim);
            double norm = 0.0;
            for (uint32_t j = 0; j < dim; ++j) {
                const double value = (next() % 1000) / 1000.0 - 0.5 + (j == c ? 0.5 : 0.0);
                example.features[j] = value;
                norm += value * value;
            }
            norm = std::sqrt(norm);
            for (double & value : example.features) value /= norm;
            dataset.examples.push_back(std::move(example));
        }
    }
    return dataset;
}

ModelConfig make_model(uint32_t d, uint32_t h, uint32_t c, uint32_t k, uint32_t r,
                       double alpha, uint32_t seed) {
    ModelConfig model;
    model.feature_dim = d;
    model.hidden_dim = h;
    model.num_classes = c;
    model.n_loops = k;
    model.alpha = alpha;
    model.adapter_rank = r;
    model.seed = seed;
    return model;
}

double loss_of(const Parameters & model, const std::vector<Example> & batch,
               const ObjectiveConfig & config) {
    return batch_objective(model, batch, config).total_loss;
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

void test_sha256() {
    CHECK(sha256_hex("abc") ==
          "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
    CHECK(sha256_hex("") ==
          "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
    CHECK(is_sha256_hex(sha256_hex("xyz")));
    CHECK(!is_sha256_hex("not-a-digest"));
    CHECK(std::string(execution_class()) == "classical-cpu-deterministic");
    CHECK(std::strstr(scope_note(), "no quantum") != nullptr);
    CHECK(status_token(Status::Ok, "") == "OBSERVED");
    CHECK(status_token(Status::NoData, "empty") == "NODATA:empty");
    CHECK(status_token(Status::Rejected, "bad") == "RED:bad");
}

void test_rights_gate() {
    CHECK(rights_trainable(distill::RightsBasis::OwnerAuthorized));
    CHECK(rights_trainable(distill::RightsBasis::Permissive));
    CHECK(rights_trainable(distill::RightsBasis::PublicDomain));
    CHECK(rights_trainable(distill::RightsBasis::OperatorOwned));
    CHECK(!rights_trainable(distill::RightsBasis::Unknown));
    CHECK(!rights_trainable(distill::RightsBasis::Proprietary));
    CHECK(!rights_trainable(distill::RightsBasis::NoLicense));
    distill::RightsBasis basis = distill::RightsBasis::Unknown;
    for (const char * name : {"unknown", "owner_authorized", "permissive",
                              "proprietary", "no_license", "public_domain",
                              "operator_owned"}) {
        CHECK(parse_rights_basis(name, basis));
    }
    CHECK(!parse_rights_basis("bogus", basis));
}

void test_featurizer() {
    FeaturizerConfig config;
    config.feature_dim = 16;
    const std::vector<double> a = featurize_text("Hello world", "do X", config);
    const std::vector<double> b = featurize_text("hello WORLD", "do x", config);
    CHECK(a.size() == 16);
    CHECK(a == b);
    double norm = 0.0;
    for (double value : a) norm += value * value;
    CHECK(close(std::sqrt(norm), 1.0, 1e-12, 1e-12));
    CHECK(featurize_text("", "", config).empty());
    CHECK(featurize_text("...", "---", config).empty());
    FeaturizerConfig zero;
    zero.feature_dim = 0;
    CHECK(featurize_text("x", "y", zero).empty());
}

void test_workspace_adapter() {
    std::vector<distill::TaskRecord> records;
    records.push_back(make_record("r1", "operator_owned", distill::SplitKind::Train, "g1"));
    records.push_back(make_record("r2", "permissive", distill::SplitKind::Eval, "g2"));
    records.push_back(make_record("r3", "proprietary", distill::SplitKind::Train, "g3"));
    records.push_back(make_record("r4", "unknown", distill::SplitKind::Train, "g4"));
    // Same group in both splits: must be excluded as a leak.
    records.push_back(make_record("r5", "operator_owned", distill::SplitKind::Eval, "g1"));
    // Typed absence: never fabricated into an example.
    distill::TaskRecord missing =
        make_record("r6", "owner_authorized", distill::SplitKind::Train, "g6");
    missing.nodata = "unreadable";
    records.push_back(missing);
    // Duplicate id.
    records.push_back(make_record("r1", "operator_owned", distill::SplitKind::Train, "g1"));

    WorkspaceAdapterConfig config;
    config.num_classes = 3;
    config.featurizer.feature_dim = 12;
    const WorkspaceAdapterReport report =
        dataset_from_workspace_records(records, label_from_record, config);
    CHECK(report.ok());
    CHECK(report.dataset.examples.size() == 2);
    CHECK(report.dataset.feature_dim == 12);
    CHECK(!report.records_sha256.empty());
    CHECK(!report.manifest_sha256.empty());
    CHECK(report.excluded.size() >= 4);
    for (const Example & example : report.dataset.examples) {
        CHECK(rights_trainable(example.rights));
        CHECK(example.features.size() == 12);
    }
    const WorkspaceAdapterReport replay =
        dataset_from_workspace_records(records, label_from_record, config);
    CHECK(replay.ok());
    CHECK(replay.records_sha256 == report.records_sha256);
    CHECK(replay.manifest_sha256 == report.manifest_sha256);
    CHECK(dataset_sha256(replay.dataset) == dataset_sha256(report.dataset));

    // Disabling the rights gate is rejected, not silently honored.
    WorkspaceAdapterConfig disabled = config;
    disabled.require_trainable_rights = false;
    const WorkspaceAdapterReport denied =
        dataset_from_workspace_records(records, label_from_record, disabled);
    CHECK(!denied.ok());
    CHECK(denied.token == "RED:rights-gate-required");

    // No admissible record -> typed NODATA, never an empty success.
    std::vector<distill::TaskRecord> all_denied;
    all_denied.push_back(make_record("x1", "no_license", distill::SplitKind::Train, "gx"));
    const WorkspaceAdapterReport empty =
        dataset_from_workspace_records(all_denied, label_from_record, config);
    CHECK(!empty.ok());
    CHECK(empty.token == "NODATA:no-admissible-records");

    // Unlabeled records are a typed absence, not label 0.
    const WorkspaceAdapterReport unlabeled = dataset_from_workspace_records(
        records, [](const distill::TaskRecord &) { return kNoLabel; }, config);
    CHECK(!unlabeled.ok());
    CHECK(unlabeled.token == "NODATA:no-admissible-records");
}

void test_fixture() {
    FixtureConfig config;
    config.num_classes = 4;
    config.pattern_dim = 8;
    config.cue_visible = 4;
    config.train_per_class = 10;
    config.eval_per_class = 6;
    config.noise = 0.1;
    config.seed = 1234;
    const FixtureReport a = make_attractor_fixture(config);
    CHECK(a.ok());
    CHECK(a.attractors.size() == 4);
    CHECK(a.dataset.examples.size() == 4 * 16);
    CHECK(a.dataset.feature_dim == 8);
    CHECK(a.dataset.num_classes == 4);
    const FixtureReport b = make_attractor_fixture(config);
    CHECK(b.ok());
    CHECK(dataset_sha256(a.dataset) == dataset_sha256(b.dataset));
    std::size_t train_count = 0;
    std::size_t eval_count = 0;
    for (const Example & example : a.dataset.examples) {
        if (example.split == "train") ++train_count;
        else ++eval_count;
        CHECK(example.label < 4);
        CHECK(rights_trainable(example.rights));
    }
    CHECK(train_count == 40);
    CHECK(eval_count == 24);
    // A cue has at most cue_visible nonzero entries.
    for (const Example & example : a.dataset.examples) {
        std::size_t nonzero = 0;
        for (double value : example.features)
            if (value != 0.0) ++nonzero;
        CHECK(nonzero <= config.cue_visible);
    }
    FixtureConfig bad = config;
    bad.cue_visible = 0;
    CHECK(!make_attractor_fixture(bad).ok());
}

void test_parameters() {
    const ModelConfig config = make_model(4, 6, 3, 3, 2, 0.7, 99);
    const Parameters p = initial_parameters(config);
    CHECK(parameters_valid(p));
    CHECK(p.alpha == 0.7);
    const std::vector<double> flat = pack_parameters(p);
    CHECK(flat.size() == parameter_count(p));
    CHECK(flat.size() == 1 + 36 + 24 + 6 + 18 + 3 + 3 * 2 * 6 + 3 * 6 * 2);
    const Parameters q = unpack_parameters(flat, 4, 6, 3, 3, 2);
    CHECK(parameters_valid(q));
    CHECK(parameters_equal_exact(p, q));
    CHECK(parameters_sha256(p) == parameters_sha256(q));
    // Determinism of initialization.
    const Parameters p2 = initial_parameters(config);
    CHECK(parameters_equal_exact(p, p2));
    // The adapter bank is an exact identity at init: B = 0 (A carries the seed).
    bool a_nonzero = false;
    for (double value : p.adapter_a) a_nonzero = a_nonzero || value != 0.0;
    CHECK(a_nonzero);
    for (double value : p.adapter_b) CHECK(value == 0.0);
    // Malformed shapes are rejected.
    Parameters broken = p;
    broken.w_core.pop_back();
    CHECK(!parameters_valid(broken));
    CHECK(pack_parameters(broken).empty());
}

void test_forward_basics() {
    // Zero core weights: f_k = 0 for every pass, residual zero.
    ModelConfig config = make_model(3, 4, 2, 4, 0, 1.0, 7);
    Parameters zero = initial_parameters(config);
    std::fill(zero.w_core.begin(), zero.w_core.end(), 0.0);
    std::fill(zero.u_in.begin(), zero.u_in.end(), 0.0);
    std::fill(zero.v_out.begin(), zero.v_out.end(), 0.0);
    const std::vector<double> x = {0.2, -0.4, 0.7};
    const ForwardTrace trace = forward(zero, x);
    CHECK(trace.logits.size() == 2);
    for (const auto & f : trace.f)
        for (double value : f) CHECK(value == 0.0);
    CHECK(trace.mean_residual_sq == 0.0);
    CHECK(trace.final_residual == 0.0);

    // alpha = 1: h_{k+1} == f_k exactly; alpha = 0.5: the average step.
    ModelConfig half_config = config;
    half_config.alpha = 0.5;
    const Parameters half = initial_parameters(half_config);
    const ForwardTrace half_trace = forward(half, x);
    CHECK(half_trace.h.size() == 5);
    for (uint32_t k = 0; k < 4; ++k) {
        for (uint32_t j = 0; j < 4; ++j) {
            const double expected =
                0.5 * half_trace.h[k][j] + 0.5 * half_trace.f[k][j];
            CHECK(close(half_trace.h[k + 1][j], expected, 1e-15, 1e-15));
        }
    }
    // Shape mismatch fails closed to an empty trace.
    CHECK(forward(half, {1.0}).logits.empty());
}

void test_gradient_finite_difference() {
    const ModelConfig config = make_model(3, 4, 3, 3, 1, 0.6, 4242);
    Parameters p = initial_parameters(config);
    // A small deterministic offset so the point is not at an initialization
    // symmetry.
    for (std::size_t i = 0; i < p.w_core.size(); ++i)
        p.w_core[i] += 0.05 * std::sin(double(i) + 1.0);
    std::vector<Example> batch;
    for (uint32_t i = 0; i < 3; ++i) {
        Example example;
        example.example_id = "fd-" + std::to_string(i);
        example.split = "train";
        example.label = i % 3;
        example.rights = distill::RightsBasis::OperatorOwned;
        example.features = {0.3 - 0.1 * i, -0.2 + 0.15 * i, 0.5 * std::cos(double(i))};
        batch.push_back(std::move(example));
    }
    const std::vector<ObjectiveConfig> configs = {
            ObjectiveConfig{1.0, 0.7, 0.0},
            ObjectiveConfig{1.0, 0.7, 0.5},
    };
    for (const ObjectiveConfig & objective_config : configs) {
        const Objective objective = batch_objective(p, batch, objective_config);
        CHECK(std::isfinite(objective.total_loss));
        CHECK(objective.gradient.size() == pack_parameters(p).size());

        const std::vector<double> flat = pack_parameters(p);
        const double eps = 1e-6;
        std::size_t checked = 0;
        std::size_t mismatches = 0;
        for (std::size_t i = 0; i < flat.size(); ++i) {
            std::vector<double> plus = flat;
            std::vector<double> minus = flat;
            plus[i] += eps;
            minus[i] -= eps;
            const Parameters p_plus = unpack_parameters(plus, 3, 4, 3, 3, 1);
            const Parameters p_minus = unpack_parameters(minus, 3, 4, 3, 3, 1);
            if (!parameters_valid(p_plus) || !parameters_valid(p_minus)) continue;
            const double l_plus = loss_of(p_plus, batch, objective_config);
            const double l_minus = loss_of(p_minus, batch, objective_config);
            if (!std::isfinite(l_plus) || !std::isfinite(l_minus)) continue;
            const double fd = (l_plus - l_minus) / (2.0 * eps);
            const double analytic = objective.gradient[i];
            ++checked;
            if (!close(fd, analytic, 1e-4, 1e-6)) {
                ++mismatches;
                if (mismatches <= 3) {
                    std::fprintf(stderr,
                                 "  [grad w=%.2f] index=%zu fd=%.12g analytic=%.12g\n",
                                 objective_config.pass_ce_weight, i, fd, analytic);
                }
            }
        }
        CHECK(checked >= flat.size() - 1);  // alpha is included too
        CHECK_MSG(mismatches == 0,
                  "analytic gradient must match central differences");
    }
}

void test_objective_controls() {
    const ModelConfig config = make_model(4, 5, 3, 5, 0, 1.0, 11);
    Parameters p = initial_parameters(config);
    std::vector<Example> batch;
    Example example;
    example.example_id = "c-0";
    example.split = "train";
    example.label = 1;
    example.rights = distill::RightsBasis::OperatorOwned;
    example.features = {0.4, -0.3, 0.9, 0.1};
    batch.push_back(example);

    const Objective ce_only = batch_objective(p, batch, ObjectiveConfig{1.0, 0.0});
    const Objective with_consistency =
        batch_objective(p, batch, ObjectiveConfig{1.0, 0.5});
    CHECK(std::isfinite(ce_only.total_loss));
    CHECK(close(ce_only.total_loss, ce_only.ce_loss, 1e-15, 1e-15));
    CHECK(ce_only.consistency_loss >= 0.0);
    CHECK(with_consistency.total_loss > ce_only.total_loss);
    // The consistency term changes the gradient (it is not a no-op).
    bool differs = false;
    for (std::size_t i = 0; i < ce_only.gradient.size(); ++i) {
        if (std::fabs(ce_only.gradient[i] - with_consistency.gradient[i]) > 1e-15) {
            differs = true;
            break;
        }
    }
    CHECK(differs);
    // Empty batch is a typed no-data objective, not a zero loss.
    const Objective empty = batch_objective(p, {}, ObjectiveConfig{1.0, 0.5});
    CHECK(!std::isfinite(empty.total_loss));
    CHECK(empty.gradient.empty());
}

void test_training_determinism() {
    const Dataset dataset = make_loop_dataset(4, 3, 12, 6, 777);
    const DatasetReport check = validate_dataset(dataset);
    CHECK(check.ok());
    const ModelConfig model = make_model(4, 8, 3, 3, 0, 1.0, 2024);
    TrainConfig config;
    config.seed = 555;
    config.epochs = 20;
    config.batch_size = 4;
    config.learning_rate = 0.03;
    config.consistency_weight = 0.3;
    const TrainResult a = train(dataset, model, config);
    CHECK(a.ok());
    CHECK(std::isfinite(a.eval_before.loss));
    CHECK(std::isfinite(a.eval_after.loss));
    CHECK(a.eval_after.loss <= a.eval_before.loss + 1e-9);
    // Matched control: the consistency term (not just extra epochs) reduces the
    // fixed-point residual relative to CE-only training on the same seed/config.
    TrainConfig ce_only_config = config;
    ce_only_config.consistency_weight = 0.0;
    const TrainResult ce_only = train(dataset, model, ce_only_config);
    CHECK(ce_only.ok());
    CHECK(a.eval_after.consistency_loss < ce_only.eval_after.consistency_loss);
    CHECK(a.eval_after.final_residual < ce_only.eval_after.final_residual);
    CHECK(!a.history.empty());
    CHECK(!a.parameters_sha256.empty());
    CHECK(!a.checkpoint_sha256.empty());
    const TrainResult b = train(dataset, model, config);
    CHECK(b.ok());
    CHECK(a.parameters_sha256 == b.parameters_sha256);
    CHECK(a.history.size() == b.history.size());
    for (std::size_t i = 0; i < a.history.size(); ++i)
        CHECK(a.history[i].parameters_sha256 == b.history[i].parameters_sha256);

    // Different seed -> different trajectory (the seed is real).
    TrainConfig other = config;
    other.seed = 556;
    const TrainResult c = train(dataset, model, other);
    CHECK(c.ok());
    CHECK(c.parameters_sha256 != a.parameters_sha256);

    // Malformed configs fail closed.
    TrainConfig bad = config;
    bad.epochs = 0;
    CHECK(!train(dataset, model, bad).ok());
    // Readout-only arm: the loop core is frozen bit-exactly, V/c still learn.
    TrainConfig readout_only = config;
    readout_only.train_core = false;
    readout_only.epochs = 5;
    const TrainResult frozen = train(dataset, model, readout_only);
    CHECK(frozen.ok());
    const Parameters initial = initial_parameters(model);
    CHECK(frozen.parameters.w_core == initial.w_core);
    CHECK(frozen.parameters.u_in == initial.u_in);
    CHECK(frozen.parameters.v_out != initial.v_out);
}

void test_checkpoint() {
    const Dataset dataset = make_loop_dataset(4, 3, 10, 5, 888);
    const ModelConfig model = make_model(4, 6, 3, 3, 2, 0.8, 321);
    TrainConfig config;
    config.seed = 99;
    config.epochs = 4;
    config.learning_rate = 0.02;
    config.train_adapter = true;
    config.consistency_weight = 0.4;
    const TrainResult trained = train(dataset, model, config);
    CHECK(trained.ok());

    Checkpoint checkpoint;
    checkpoint.epoch = trained.best_epoch;
    checkpoint.step = 17;
    checkpoint.model = model;
    checkpoint.train = config;
    checkpoint.dataset_sha256 = dataset_sha256(dataset);
    checkpoint.parameters = trained.parameters;
    checkpoint.best_eval_loss = trained.best_eval_loss;
    checkpoint.best_epoch = trained.best_epoch;
    checkpoint.weights_sha256 = parameters_sha256(trained.parameters);
    checkpoint.config_sha256 = config_sha256(model, config);
    checkpoint.checkpoint_sha256 = checkpoint_sha256(checkpoint);
    CHECK(verify_checkpoint(checkpoint).ok());

    const std::string text = serialize_checkpoint(checkpoint);
    const CheckpointReport parsed = deserialize_checkpoint(text);
    CHECK(parsed.ok());
    CHECK(parameters_equal_exact(parsed.checkpoint.parameters, checkpoint.parameters));
    CHECK(parsed.checkpoint.checkpoint_sha256 == checkpoint.checkpoint_sha256);

    // Tampered weights -> RED:checkpoint-tamper.
    Checkpoint tampered = checkpoint;
    tampered.parameters.v_out[0] += 1e-3;
    const CheckpointReport tamper_report = verify_checkpoint(tampered);
    CHECK(!tamper_report.ok());
    CHECK(tamper_report.token == "RED:checkpoint-tamper");

    // Malformed text -> RED:checkpoint-malformed.
    CHECK(deserialize_checkpoint("not a checkpoint").token == "RED:checkpoint-malformed");
    CHECK(deserialize_checkpoint(text + "extra=1\n").token == "RED:checkpoint-malformed");
}

ExperimentConfig small_experiment_config(uint32_t cue_visible = 3) {
    ExperimentConfig config;
    config.fixture.num_classes = 3;
    config.fixture.pattern_dim = 6;
    config.fixture.cue_visible = cue_visible;
    config.fixture.train_per_class = 8;
    config.fixture.eval_per_class = 5;
    config.fixture.noise = 0.1;
    config.fixture.seed = 424242;
    config.model = make_model(6, 8, 3, 3, 2, 1.0, 0);
    config.train.seed = 0;
    config.train.epochs = 20;
    config.train.batch_size = 4;
    config.train.learning_rate = 0.02;
    config.train.consistency_weight = 0.5;
    config.seeds = 2;
    config.base_seed = 314159;
    config.eval_depths = {1, 3, 6};
    return config;
}

void test_adapter_bank_export() {
    using namespace cyber_llama::loop_adapter;
    const Dataset dataset = make_loop_dataset(6, 3, 8, 4, 1);
    const ModelConfig model = make_model(6, 8, 3, 3, 2, 0.8, 0);
    TrainConfig train_config;
    train_config.seed = 7;
    train_config.epochs = 8;
    train_config.batch_size = 4;
    train_config.learning_rate = 0.02;
    train_config.train_adapter = true;
    const TrainResult result = train(dataset, model, train_config);
    CHECK(result.ok());
    const Report bank = trained_adapter_bank(
            result.parameters, config_sha256(model, train_config),
            dataset_sha256(dataset));
    CHECK(bank.ok());
    CHECK(bank.bank.hidden_dim == 8);
    CHECK(bank.bank.n_loops == 3);
    CHECK(bank.bank.adapter_rank == 2);
    CHECK(bank.bank.provenance_parameters_sha256 ==
          parameters_sha256(result.parameters));
    CHECK(verify_bank(bank.bank).ok());
    const std::string text = serialize_bank(bank.bank);
    const Report parsed = deserialize_bank(text);
    CHECK(parsed.ok());
    CHECK(parsed.bank.bank_sha256 == bank.bank.bank_sha256);
    // A model without a per-loop adapter has nothing to export: typed NODATA.
    Parameters plain = result.parameters;
    plain.adapter_rank = 0;
    plain.adapter_a.clear();
    plain.adapter_b.clear();
    CHECK(trained_adapter_bank(plain).token == "NODATA:no-adapter-bank");
}

void test_experiment() {
    const ExperimentConfig config = small_experiment_config();

    const ExperimentReport report = run_experiment(config);
    CHECK(report.ok());
    CHECK(report.arms.size() == 6);
    CHECK(!report.dataset_sha256.empty());
    CHECK(!report.config_sha256.empty());
    CHECK(!report.fixture_attractors_sha256.empty());
    CHECK(std::isfinite(report.paired_accuracy_advantage));
    CHECK(std::isfinite(report.paired_loss_advantage));
    CHECK(std::isfinite(report.paired_residual_advantage));
    CHECK(report.conclusion == "ADVANTAGE_OBSERVED" ||
          report.conclusion == "NO_ADVANTAGE_OBSERVED");
    // Per-depth honest comparison against the unlooped baseline.
    CHECK(report.depth_comparison.size() == 3);
    CHECK(std::isfinite(report.paired_accuracy_advantage_vs_no_loop));
    CHECK(report.unlooped_conclusion == "ADVANTAGE_ALL_DEPTHS" ||
          report.unlooped_conclusion == "ADVANTAGE_PARTIAL_DEPTHS" ||
          report.unlooped_conclusion == "NO_ADVANTAGE_VS_UNLOOPED");
    for (const DepthComparison & dc : report.depth_comparison) {
        CHECK(dc.seeds == 2);
        CHECK(dc.wins + dc.losses + dc.ties == 2);
        CHECK(dc.all_seeds_nonnegative == (dc.losses == 0));
        CHECK(std::isfinite(dc.accuracy_delta));
        CHECK(std::isfinite(dc.no_loop_accuracy));
    }

    std::size_t loop_aware_index = report.arms.size();
    std::size_t shuffled_index = report.arms.size();
    for (std::size_t i = 0; i < report.arms.size(); ++i) {
        const ArmMetrics & arm = report.arms[i];
        CHECK(arm.status == "OBSERVED:ok");
        CHECK(arm.seed_accuracy.size() == 2);
        CHECK(arm.depth.size() == 3);
        if (arm.arm == Arm::LoopAware) loop_aware_index = i;
        if (arm.arm == Arm::ShuffledData) shuffled_index = i;
    }
    CHECK(loop_aware_index < report.arms.size());
    CHECK(shuffled_index < report.arms.size());
    // The shuffled-label control must not beat the real-label arm on the mean.
    const double real_mean = [&] {
        double sum = 0.0;
        for (double value : report.arms[loop_aware_index].seed_accuracy) sum += value;
        return sum / double(report.arms[loop_aware_index].seed_accuracy.size());
    }();
    const double shuffled_mean = [&] {
        double sum = 0.0;
        for (double value : report.arms[shuffled_index].seed_accuracy) sum += value;
        return sum / double(report.arms[shuffled_index].seed_accuracy.size());
    }();
    CHECK_MSG(shuffled_mean <= real_mean + 1e-12, "shuffled control must not win");

    // Receipt: canonical, sealed, and tamper-evident.
    const std::string body = experiment_receipt_body(report);
    CHECK(report.payload_sha256 == sha256_hex(body));
    const std::string json = experiment_receipt_json(report);
    CHECK(json_valid(json));
    std::string reason;
    CHECK(verify_experiment_receipt(json, &reason));
    CHECK(reason == "OK:verified");
    std::string tampered = json;
    const std::size_t pos = tampered.find("\"accuracy\":");
    CHECK(pos != std::string::npos);
    if (pos != std::string::npos) {
        // Flip one digit after the key.
        std::size_t digit = pos + std::strlen("\"accuracy\":");
        while (digit < tampered.size() && !(tampered[digit] >= '0' && tampered[digit] <= '9'))
            ++digit;
        if (digit < tampered.size())
            tampered[digit] = tampered[digit] == '0' ? '1' : '0';
    }
    CHECK(!verify_experiment_receipt(tampered, &reason));
    CHECK(reason == "payload-sha256-mismatch");
    CHECK(!verify_experiment_receipt("{}", &reason));
}

void test_suite() {
    std::vector<ExperimentConfig> configs;
    configs.push_back(small_experiment_config(5));
    configs.push_back(small_experiment_config(3));
    SuiteReport suite = run_replication_suite(configs);
    CHECK(suite.ok());
    CHECK(suite.experiments.size() == 2);
    CHECK(suite.conclusion == "REPLICATED_ADVANTAGE" ||
          suite.conclusion == "PARTIAL_ADVANTAGE" ||
          suite.conclusion == "NO_ADVANTAGE_OBSERVED");
    CHECK(suite.advantage_count <= 2);
    CHECK(suite.residual_advantage_count <= 2);

    const std::string json = suite_receipt_json(suite);
    CHECK(json_valid(json));
    std::string reason;
    CHECK(verify_suite_receipt(json, &reason));
    CHECK(reason == "OK:verified");

    // Tamper with the summary conclusion: the payload must not verify.
    std::string tampered = json;
    const std::size_t pos = tampered.find("\"experiments\":");
    CHECK(pos != std::string::npos);
    if (pos != std::string::npos) tampered[pos + 1] = 'X';
    CHECK(!verify_suite_receipt(tampered, &reason));
    CHECK(reason == "payload-sha256-mismatch");

    const SuiteReport empty = run_replication_suite({});
    CHECK(!empty.ok());
    CHECK(empty.token == "NODATA:no-experiments");
}

void test_dataset_validation() {
    Dataset dataset = make_loop_dataset(4, 3, 4, 2, 1);
    CHECK(validate_dataset(dataset).ok());
    Dataset leak = dataset;
    leak.examples[0].group = "shared";
    leak.examples.back().group = "shared";
    leak.examples.back().split = "eval";
    leak.examples[0].split = "train";
    CHECK(validate_dataset(leak).token == "RED:split-leak");
    Dataset denied = dataset;
    denied.examples[0].rights = distill::RightsBasis::Proprietary;
    CHECK(validate_dataset(denied).token == "RED:rights-denied");
    Dataset malformed = dataset;
    malformed.examples[0].features.pop_back();
    CHECK(validate_dataset(malformed).token == "RED:feature-shape");
    Dataset empty;
    empty.feature_dim = 4;
    empty.num_classes = 3;
    CHECK(validate_dataset(empty).token == "NODATA:empty-dataset");
}

ExperimentConfig production_experiment_config() {
    // Hard attractor task: 8 classes, 12-dim patterns, 30% cue noise.
    ExperimentConfig config;
    config.fixture.num_classes = 8;
    config.fixture.pattern_dim = 12;
    config.fixture.cue_visible = 3;
    config.fixture.train_per_class = 16;
    config.fixture.eval_per_class = 8;
    config.fixture.noise = 0.3;
    config.fixture.seed = 0x5eed10c0ULL;
    config.model = make_model(12, 24, 8, 4, 4, 0.7, 0);
    config.train.seed = 0;
    config.train.epochs = 80;
    config.train.batch_size = 8;
    config.train.learning_rate = 0.02;
    config.train.consistency_weight = 0.5;
    config.train.weight_decay = 0.0001;
    config.seeds = 10;
    config.base_seed = 0x5eed1234u;
    config.eval_depths = {1, 2, 4, 8};
    return config;
}

// Pre-declared replication set: only cue visibility changes (5/4/3/2 of 12
// visible bits), so the suite is a hardness sweep rather than a cherry-pick.
std::vector<ExperimentConfig> production_suite_configs() {
    std::vector<ExperimentConfig> configs;
    for (uint32_t cue : {5u, 4u, 3u, 2u}) {
        ExperimentConfig config = production_experiment_config();
        config.fixture.cue_visible = cue;
        configs.push_back(config);
    }
    return configs;
}

int emit_experiment(const char * path) {
    const ExperimentReport report = run_experiment(production_experiment_config());
    if (!report.ok()) {
        std::fprintf(stderr, "experiment failed: %s\n", report.token.c_str());
        return 1;
    }
    const std::string json = experiment_receipt_json(report);
    std::string reason;
    if (!verify_experiment_receipt(json, &reason)) {
        std::fprintf(stderr, "receipt self-verification failed: %s\n", reason.c_str());
        return 2;
    }
    std::FILE * file = std::fopen(path, "wb");
    if (file == nullptr) {
        std::fprintf(stderr, "cannot open %s\n", path);
        return 3;
    }
    std::fwrite(json.data(), 1, json.size(), file);
    std::fclose(file);
    std::printf("conclusion=%s\n", report.conclusion.c_str());
    std::printf("payload_sha256=%s\n", report.payload_sha256.c_str());
    std::printf("paired_accuracy_advantage=%.6f\n", report.paired_accuracy_advantage);
    std::printf("paired_loss_advantage=%.6f\n", report.paired_loss_advantage);
    std::printf("paired_residual_advantage=%.6f\n", report.paired_residual_advantage);
    std::printf("path=%s\n", path);
    return 0;
}

int emit_adapter_bank(const char * path) {
    // Reproducible: the same deterministic fixture/model/train configuration as
    // the production experiment, with the per-loop adapter enabled.
    const ExperimentConfig config = production_experiment_config();
    const FixtureReport fixture = make_attractor_fixture(config.fixture);
    if (!fixture.ok()) {
        std::fprintf(stderr, "fixture failed: %s\n", fixture.token.c_str());
        return 1;
    }
    ModelConfig model = config.model;
    model.feature_dim = fixture.dataset.feature_dim;
    model.num_classes = fixture.dataset.num_classes;
    TrainConfig train_config = config.train;
    train_config.train_adapter = true;
    const TrainResult trained = train(fixture.dataset, model, train_config);
    if (!trained.ok()) {
        std::fprintf(stderr, "training failed: %s\n", trained.token.c_str());
        return 1;
    }
    const loop_adapter::Report bank = trained_adapter_bank(
            trained.parameters, config_sha256(model, train_config),
            dataset_sha256(fixture.dataset));
    if (!bank.ok()) {
        std::fprintf(stderr, "adapter bank failed: %s\n", bank.token.c_str());
        return 1;
    }
    const loop_adapter::Report saved = loop_adapter::save_bank_file(path, bank.bank);
    if (!saved.ok()) {
        std::fprintf(stderr, "cannot write %s: %s\n", path, saved.token.c_str());
        return 1;
    }
    std::printf("bank_sha256=%s\n", bank.bank.bank_sha256.c_str());
    std::printf("parameters_sha256=%s\n",
                trained.parameters_sha256.c_str());
    std::printf("hidden_dim=%u n_loops=%u adapter_rank=%u\n",
                bank.bank.hidden_dim, bank.bank.n_loops, bank.bank.adapter_rank);
    std::printf("path=%s\n", path);
    return 0;
}

int emit_suite(const char * path, int file_count, char ** files) {
    SuiteReport report = run_replication_suite(production_suite_configs());
    if (!report.ok()) {
        std::fprintf(stderr, "suite failed: %s\n", report.token.c_str());
        return 1;
    }
    for (int i = 0; i < file_count; ++i) {
        const std::string content = read_file(files[i]);
        if (content.empty()) {
            std::fprintf(stderr, "cannot read provenance file %s\n", files[i]);
            return 3;
        }
        report.files.emplace_back(files[i], sha256_hex(content));
    }
    char summary[160];
    std::snprintf(summary, sizeof(summary),
                  "in-process unit checks: %d passed, %d failed", g_runner.passed,
                  g_runner.failed);
    report.tests_summary = summary;
    const std::string json = suite_receipt_json(report);
    std::string reason;
    if (!verify_suite_receipt(json, &reason)) {
        std::fprintf(stderr, "suite receipt self-verification failed: %s\n", reason.c_str());
        return 2;
    }
    std::FILE * file = std::fopen(path, "wb");
    if (file == nullptr) {
        std::fprintf(stderr, "cannot open %s\n", path);
        return 3;
    }
    std::fwrite(json.data(), 1, json.size(), file);
    std::fclose(file);
    std::printf("conclusion=%s\n", report.conclusion.c_str());
    std::printf("advantage_count=%u residual_advantage_count=%u\n",
                report.advantage_count, report.residual_advantage_count);
    std::printf("payload_sha256=%s\n", sha256_hex(suite_receipt_body(report)).c_str());
    std::printf("path=%s\n", path);
    return g_runner.failed == 0 ? 0 : 4;
}

void run_all_tests() {
    test_sha256();
    test_rights_gate();
    test_featurizer();
    test_dataset_validation();
    test_workspace_adapter();
    test_fixture();
    test_parameters();
    test_forward_basics();
    test_objective_controls();
    test_gradient_finite_difference();
    test_training_determinism();
    test_checkpoint();
    test_adapter_bank_export();
    test_experiment();
    test_suite();
}

}  // namespace

int main(int argc, char ** argv) {
    if (argc >= 3 && std::string(argv[1]) == "--emit-experiment") {
        return emit_experiment(argv[2]);
    }
    if (argc >= 3 && std::string(argv[1]) == "--emit-experiment-suite") {
        run_all_tests();
        return emit_suite(argv[2], argc - 3, argv + 3);
    }
    if (argc >= 3 && std::string(argv[1]) == "--emit-adapter-bank") {
        return emit_adapter_bank(argv[2]);
    }
    run_all_tests();
    std::printf("checks: %d passed, %d failed\n", g_runner.passed, g_runner.failed);
    return g_runner.failed == 0 ? 0 : 1;
}
