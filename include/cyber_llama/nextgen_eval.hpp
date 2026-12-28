#pragma once

// -----------------------------------------------------------------------------
// Clean-room deterministic paired evaluation / statistics harness prototype
// (R133).
//
// Classical scalar CPU only. No GPU, network, filesystem, wall-clock, model
// weights or llama/ggml dependencies. All fixture labels used in tests are
// SYNTHETIC. No physical/quantum speedup or production model-accuracy claim is
// made by this module; it only computes exact/closed-form statistics over
// caller-provided paired observations and seals canonical JSON receipts.
//
// Fail-closed law:
//   - Ok       -> status token "OBSERVED" (never a fabricated pass colour)
//   - NoData   -> "NODATA:<reason>" (missing prereg, absent/insufficient pairs,
//                 missing manifest entry, unsealed manifest, missing power plan)
//   - Rejected -> "RED:<reason>" (tamper, contamination, held-out leakage,
//                 duplicate observations, producer==judge, digest mismatch)
// -----------------------------------------------------------------------------

#include <cstdint>
#include <string>
#include <vector>

namespace cyber_llama {
namespace nextgen_eval {

// "classical-cpu-deterministic" (no physical/quantum claim).
const char * execution_class() noexcept;
const char * scope_note() noexcept;

enum class EvalStatus : int32_t {
    Ok = 0,
    NoData = 1,
    Rejected = 2,
};

const char * status_name(EvalStatus status) noexcept;

enum class OutcomeKind : int32_t {
    Binary = 0,
    Categorical = 1,
    Continuous = 2,
};

enum class Arm : int32_t {
    Control = 0,
    Treatment = 1,
};

// Canonical JSON + SHA-256 helpers used by manifests and receipts.
std::string sha256_hex(const std::string & bytes);
std::string manifest_canonical_json(const struct HeldOutManifest & manifest);
std::string manifest_seal_sha256(const HeldOutManifest & manifest);

struct Preregistration {
    std::string protocol_id;
    std::string prereg_sha256;           // must be 64 lowercase hex chars
    std::string primary_metric = "binary_accuracy";
    double alpha = 0.05;                 // two-sided family-wise level per comparison
    double equivalence_margin = 0.05;    // TOST margin; <=0 -> TOST NODATA
    uint32_t min_pairs = 30;
    double target_power = 0.80;
    uint32_t bootstrap_resamples = 2000;
    uint64_t bootstrap_seed = 0x5231333331333333ULL; // "R1333133"
    // Planned assumptions for sample-size / power calculations. Missing zeros
    // produce typed NODATA rather than borrowing observed post-hoc values.
    double planned_p01 = 0.10;
    double planned_p10 = 0.05;
    double planned_continuous_delta = 0.0;
    double planned_continuous_sd = 0.0;
};

struct ProducerJudge {
    std::string producer_id; // model / inference producer of outcomes
    std::string judge_id;    // independent grader / judge
};

struct ManifestEntry {
    std::string item_id;
    std::string split;       // evaluated items must be "heldout"
    bool contaminated = false;
    std::string item_sha256; // content digest; enforced when non-empty
};

struct HeldOutManifest {
    std::string manifest_id;
    std::vector<ManifestEntry> entries;
    std::string manifest_sha256; // seal over manifest_canonical_json(this)
};

struct PairedObservation {
    std::string task_id;
    std::string model_id;
    std::string feature_id;
    std::string item_id;
    Arm arm = Arm::Control;
    OutcomeKind kind = OutcomeKind::Binary;
    bool correct = false;         // Binary outcome (true = success)
    std::string category;         // Categorical label
    double value = 0.0;           // Continuous outcome (must be finite)
    std::string item_sha256;      // observation content digest
};

struct IntervalResult {
    bool defined = false;
    uint64_t successes = 0;
    uint64_t n = 0;
    double point = 0.0;
    double lower = 0.0;
    double upper = 0.0;
    double alpha = 0.05;
    std::string nodata;
};

struct McnemarExactResult {
    bool defined = false;
    uint64_t gain = 0; // control=0, treatment=1
    uint64_t loss = 0; // control=1, treatment=0
    uint64_t discordant = 0;
    double p_two_sided = 1.0;
    double p_one_sided_greater = 1.0; // H1: gain > loss
    double p_one_sided_less = 1.0;    // H1: gain < loss
};

struct PairedTResult {
    bool defined = false;
    double t_stat = 0.0;
    double df = 0.0;
    double p_two_sided = 1.0;
    double mean_difference = 0.0;
    double sd_difference = 0.0;
    std::string nodata;
};

struct BootstrapResult {
    bool defined = false;
    uint64_t seed = 0;
    uint32_t resamples = 0;
    uint64_t n = 0;
    double confidence = 0.95;
    double point = 0.0;
    double lower = 0.0;
    double upper = 0.0;
    std::string nodata;
};

struct EffectSizeResult {
    bool defined = false;
    bool risk_difference_defined = false;
    bool cohens_h_defined = false;
    bool matched_odds_ratio_defined = false;
    bool mean_difference_defined = false;
    bool cohens_dz_defined = false;
    bool categorical_defined = false;
    double risk_difference = 0.0;
    double cohens_h = 0.0;
    // Haldane-corrected matched odds ratio (gain+0.5)/(loss+0.5).
    double matched_odds_ratio = 0.0;
    double matched_odds_ratio_log = 0.0;
    bool odds_ratio_haldane_corrected = true;
    double mean_difference = 0.0;
    double cohens_dz = 0.0;
    double categorical_agreement = 0.0;
    double categorical_change_rate = 0.0;
    std::string nodata;
};

struct TostResult {
    bool defined = false;
    bool equivalent = false;
    double margin = 0.0;
    double estimate = 0.0;
    double ci_lower = 0.0;
    double ci_upper = 0.0;
    double p_lower = 1.0; // H0: effect <= -margin
    double p_upper = 1.0; // H0: effect >= +margin
    double alpha = 0.05;
    std::string method;
    std::string nodata;
};

struct PowerResult {
    bool defined = false;
    double alpha = 0.05;
    double target_power = 0.80;
    double assumed_p01 = 0.0;
    double assumed_p10 = 0.0;
    double assumed_delta = 0.0;
    double assumed_sd = 0.0;
    uint64_t required_pairs = 0;
    std::string method;
    std::string nodata;
};

struct CategoryCount {
    std::string label;
    uint64_t control = 0;
    uint64_t treatment = 0;
};

// ---- Exact / closed-form statistics -----------------------------------------

// Exact McNemar from discordant pair counts (Binomial(n, 0.5) conditional).
double mcnemar_exact_two_sided(uint64_t gain, uint64_t loss);
double mcnemar_exact_one_sided_greater(uint64_t gain, uint64_t loss);
double mcnemar_exact_one_sided_less(uint64_t gain, uint64_t loss);

IntervalResult wilson_interval(uint64_t successes, uint64_t n, double alpha = 0.05);
IntervalResult clopper_pearson_interval(uint64_t successes, uint64_t n,
                                        double alpha = 0.05);

// Deterministic percentile paired bootstrap over per-pair differences.
BootstrapResult paired_bootstrap_ci(const std::vector<double> & paired_differences,
                                    uint64_t seed, uint32_t resamples,
                                    double alpha = 0.05);

PowerResult required_sample_size_mcnemar(double p01, double p10,
                                         double alpha = 0.05,
                                         double target_power = 0.80);
PowerResult required_sample_size_paired_means(double delta, double sd,
                                               double alpha = 0.05,
                                               double target_power = 0.80);

// Two-sided student-t CDF (exposed for tests/diagnostics).
double student_t_cdf(double t, double df);

// ---- Evaluation request / result --------------------------------------------

struct EvalRequest {
    Preregistration prereg;
    ProducerJudge separation;
    HeldOutManifest manifest;
    std::vector<PairedObservation> observations;
};

struct ComparisonResult {
    std::string task_id;
    std::string model_id;
    std::string feature_id;
    OutcomeKind kind = OutcomeKind::Binary;
    EvalStatus status = EvalStatus::Ok;
    std::string status_token = "OBSERVED";
    uint64_t control_count = 0;
    uint64_t treatment_count = 0;
    uint64_t paired_count = 0;
    uint64_t unpaired_control = 0;
    uint64_t unpaired_treatment = 0;
    uint64_t duplicate_count = 0;

    // Binary 2x2 pair table.
    uint64_t n00 = 0;
    uint64_t n01 = 0; // gain
    uint64_t n10 = 0; // loss
    uint64_t n11 = 0;

    double control_success_rate = 0.0;
    double treatment_success_rate = 0.0;
    double control_mean = 0.0;
    double treatment_mean = 0.0;
    double mean_difference = 0.0;

    McnemarExactResult mcnemar;
    PairedTResult paired_t;
    IntervalResult control_wilson;
    IntervalResult control_clopper_pearson;
    IntervalResult treatment_wilson;
    IntervalResult treatment_clopper_pearson;
    BootstrapResult bootstrap_ci;
    std::string bootstrap_metric;
    EffectSizeResult effect;
    TostResult tost;
    PowerResult power;
    std::vector<CategoryCount> category_counts;
    std::vector<std::string> nodata;   // global + sub-analysis NODATA tokens
    std::vector<std::string> rejected; // RED tokens
};

struct EvalReceipt {
    EvalStatus status = EvalStatus::Ok;
    std::string status_token = "OBSERVED";
    std::string execution_class;
    std::string scope_note;
    std::string protocol_id;
    std::string prereg_sha256;
    std::string producer_id;
    std::string judge_id;
    std::string manifest_id;
    std::string manifest_sha256; // seal recomputed from entries
    std::string dataset_sha256;
    double alpha = 0.05;
    double equivalence_margin = 0.05;
    uint32_t min_pairs = 0;
    uint32_t bootstrap_resamples = 0;
    uint64_t bootstrap_seed = 0;
    std::vector<std::string> nodata;
    std::vector<std::string> rejected;
    std::vector<ComparisonResult> comparisons;

    std::string canonical_json;
    std::string receipt_sha256;
};

EvalReceipt evaluate_paired(const EvalRequest & request);

std::string canonical_json_for(const EvalReceipt & receipt);
bool verify_receipt(const EvalReceipt & receipt);

} // namespace nextgen_eval
} // namespace cyber_llama
