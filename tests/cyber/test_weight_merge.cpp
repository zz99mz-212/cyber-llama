// Standalone C++17 deterministic unit suite for:
//   - cyber_llama::merge (weight-merge / model-soup engine prototype)
// Zero external test framework dependencies. Every fixture is SYNTHETIC:
// small hand-computed float64 tensors plus metadata descriptors. A green run
// here is not a claim of merge quality on real models.

#include "cyber_llama/weight_merge.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

namespace {

using cyber_llama::merge::ControlScores;
using cyber_llama::merge::MemberWeight;
using cyber_llama::merge::MergeLimits;
using cyber_llama::merge::MergeMethod;
using cyber_llama::merge::MergeRecipe;
using cyber_llama::merge::MergeReport;
using cyber_llama::merge::MergeRequest;
using cyber_llama::merge::MergeStatus;
using cyber_llama::merge::ModelHeader;
using cyber_llama::merge::RightsClass;
using cyber_llama::merge::TensorDesc;
using cyber_llama::merge::TensorDType;

using cyber_llama::merge::canonical_recipe_digest;
using cyber_llama::merge::dtype_name;
using cyber_llama::merge::evaluate_controls;
using cyber_llama::merge::merge_execution_class;
using cyber_llama::merge::merge_models;
using cyber_llama::merge::merge_sha256_hex;
using cyber_llama::merge::merge_status_reason;
using cyber_llama::merge::tensor_content_sha256;
using cyber_llama::merge::verify_model_digest;
using cyber_llama::merge::verify_recipe_digest;
using cyber_llama::merge::verify_receipt_digest;
using cyber_llama::merge::weight_merge_boundary_notice;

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

bool nearly(double a, double b, double eps = 1e-9) {
    return std::fabs(a - b) <= eps;
}

bool has_prefix(const std::string & s, const char * prefix) {
    return s.rfind(prefix, 0) == 0;
}

TensorDesc tensor(std::string name, std::vector<uint64_t> shape, std::vector<double> values,
                  TensorDType dtype = TensorDType::F32, std::string declared = "") {
    TensorDesc t;
    t.name = std::move(name);
    t.shape = std::move(shape);
    t.dtype = dtype;
    t.values = std::move(values);
    t.data_sha256 = declared.empty() ? tensor_content_sha256(t.values) : std::move(declared);
    return t;
}

TensorDesc quant_tensor(std::string name, std::vector<uint64_t> shape, std::vector<double> values,
                        uint32_t block_elems, uint32_t block_bits) {
    TensorDesc t = tensor(std::move(name), std::move(shape), std::move(values), TensorDType::Q8_0);
    t.quant_block_elems = block_elems;
    t.quant_block_bits = block_bits;
    return t;
}

ModelHeader model(std::string id, std::vector<TensorDesc> tensors,
                  RightsClass rights = RightsClass::Owned) {
    ModelHeader m;
    m.model_id = std::move(id);
    m.family = "synthetic-test-family";
    m.architecture_version = 1;
    m.rights = rights;
    m.tensors = std::move(tensors);
    return m;
}

MemberWeight mw(std::string id, double weight, bool base = false) {
    MemberWeight m;
    m.model_id = std::move(id);
    m.weight = weight;
    m.base = base;
    return m;
}

MergeRequest soup_request() {
    MergeRequest r;
    r.models = {model("synthetic-a", {tensor("w", {3}, {1.0, 2.0, 3.0})}),
                model("synthetic-b", {tensor("w", {3}, {3.0, 4.0, 5.0})})};
    r.recipe.method = MergeMethod::UniformSoup;
    r.recipe.members = {mw("synthetic-a", 1.0), mw("synthetic-b", 1.0)};
    return r;
}

// ---------------------------------------------------------------------------

void test_sha256_vectors() {
    // FIPS 180-4 known-answer vectors.
    CHECK(merge_sha256_hex(std::string("")) ==
          "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
    CHECK(merge_sha256_hex(std::string("abc")) ==
          "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
    CHECK(merge_sha256_hex(std::string("abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq")) ==
          "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1");

    // Content hash: stable, order-sensitive, -0.0 canonicalized to +0.0.
    const std::vector<double> v = {1.0, -2.5, 0.0};
    CHECK(tensor_content_sha256(v) == tensor_content_sha256(v));
    CHECK(tensor_content_sha256(v) != tensor_content_sha256({1.0, -2.5}));
    CHECK(tensor_content_sha256({0.0}) == tensor_content_sha256({-0.0}));
    CHECK(tensor_content_sha256({1.0}) != tensor_content_sha256({-1.0}));

    CHECK(std::string(merge_execution_class()) == "classical-cpu-deterministic");
    CHECK(std::string(weight_merge_boundary_notice()).find("no quantum speedup") !=
          std::string::npos);
    CHECK(std::string(merge_status_reason(MergeStatus::Ok)) == "OK");
    CHECK(std::string(merge_status_reason(MergeStatus::ShapeMismatch)) == "RED:shape-mismatch");
    CHECK(has_prefix(merge_status_reason(MergeStatus::PayloadMissing), "NODATA:"));
    CHECK(std::string(dtype_name(TensorDType::Q4_K)) == "q4_k");
}

void test_uniform_soup_exact() {
    MergeRequest req = soup_request();
    const MergeReport rep = merge_models(req);
    CHECK(rep.ok());
    CHECK(std::string(rep.reason) == "OK");
    CHECK(rep.tensors.size() == 1);
    CHECK(rep.members_merged == 2);
    CHECK(rep.total_elements == 3);
    CHECK(rep.peak_workspace_bytes > 0);

    const auto & t = rep.tensors[0];
    CHECK(t.name == "w");
    CHECK(t.shape == std::vector<uint64_t>({3}));
    CHECK(t.dtype == TensorDType::F32);
    CHECK(t.values == std::vector<double>({2.0, 3.0, 4.0}));
    CHECK(t.merged_sha256 == tensor_content_sha256(t.values));
    CHECK(t.stats.elements == 3);
    CHECK(nearly(t.stats.min_value, 2.0));
    CHECK(nearly(t.stats.max_value, 4.0));
    CHECK(nearly(t.stats.mean_abs, 3.0));
    CHECK(t.stats.scale > 0.0);
    CHECK(nearly(t.stats.sparsity, 0.0));
    CHECK(nearly(t.stats.disagreement, 0.0));

    CHECK(verify_model_digest(rep));
    CHECK(verify_receipt_digest(rep));
    CHECK(verify_recipe_digest(req.recipe, rep.recipe_digest));
    CHECK(!rep.model_digest.empty());
    CHECK(!rep.receipt_sha256.empty());
}

void test_weighted_soup_exact() {
    MergeRequest req = soup_request();
    req.recipe.method = MergeMethod::WeightedSoup;
    req.recipe.members = {mw("synthetic-a", 1.0), mw("synthetic-b", 3.0)};
    const MergeReport rep = merge_models(req);
    CHECK(rep.ok());
    // (1*x + 3*y) / 4
    CHECK(rep.tensors[0].values == std::vector<double>({2.5, 3.5, 4.5}));

    // Uniform soup ignores member weights: same result as equal soup.
    MergeRequest uni = req;
    uni.recipe.method = MergeMethod::UniformSoup;
    CHECK(merge_models(uni).tensors[0].values == std::vector<double>({2.0, 3.0, 4.0}));
}

void test_task_vector_conflict() {
    MergeRequest req;
    req.models = {model("synthetic-base", {tensor("w", {3}, {0.0, 0.0, 0.0})}),
                  model("synthetic-a", {tensor("w", {3}, {1.0, -1.0, 2.0})}),
                  model("synthetic-b", {tensor("w", {3}, {-1.0, -2.0, 1.0})})};
    req.recipe.method = MergeMethod::TaskVector;
    req.recipe.members = {mw("synthetic-base", 1.0, true), mw("synthetic-a", 1.0),
                          mw("synthetic-b", 1.0)};

    const MergeReport rep = merge_models(req);
    CHECK(rep.ok());
    // j=0: +1/-1 conflict, election 0 -> 0.
    // j=1: -1/-2 agree     -> (-1-2)/2 = -1.5.
    // j=2: +2/+1 agree     -> (2+1)/2  =  1.5.
    CHECK(rep.tensors[0].values == std::vector<double>({0.0, -1.5, 1.5}));
    CHECK(rep.tensors[0].stats.sign_conflicts == 1);
    CHECK(nearly(rep.tensors[0].stats.disagreement, 1.0 / 3.0));
    CHECK(verify_model_digest(rep));

    // TIES-like trim: keep only the 2 largest-magnitude entries of one delta.
    MergeRequest trim;
    trim.models = {model("synthetic-base", {tensor("w", {4}, {0.0, 0.0, 0.0, 0.0})}),
                   model("synthetic-a", {tensor("w", {4}, {1.0, -5.0, 2.0, -0.5})})};
    trim.recipe.method = MergeMethod::TaskVector;
    trim.recipe.trim_fraction = 0.5;
    trim.recipe.members = {mw("synthetic-base", 1.0, true), mw("synthetic-a", 1.0)};
    const MergeReport trep = merge_models(trim);
    CHECK(trep.ok());
    CHECK(trep.tensors[0].values == std::vector<double>({0.0, -5.0, 2.0, 0.0}));
    CHECK(nearly(trep.tensors[0].stats.sparsity, 0.5));

    // Without a base member the recipe is refused.
    MergeRequest nobase = req;
    nobase.recipe.members = {mw("synthetic-base", 1.0), mw("synthetic-a", 1.0),
                             mw("synthetic-b", 1.0)};
    CHECK(merge_models(nobase).status == MergeStatus::InvalidRecipe);
}

void test_dare_sparse_determinism() {
    std::vector<double> ones(64, 1.0);
    MergeRequest req;
    req.models = {model("synthetic-base", {tensor("w", {64}, std::vector<double>(64, 0.0))}),
                  model("synthetic-a", {tensor("w", {64}, ones)})};
    req.recipe.method = MergeMethod::Dare;
    req.recipe.members = {mw("synthetic-base", 1.0, true), mw("synthetic-a", 1.0)};
    req.recipe.seed = 1234;
    req.recipe.density = 0.5;
    req.recipe.rescale = 2.0;

    const MergeReport r1 = merge_models(req);
    const MergeReport r2 = merge_models(req);
    CHECK(r1.ok());
    CHECK(r2.ok());
    CHECK(r1.tensors[0].values == r2.tensors[0].values);
    CHECK(r1.model_digest == r2.model_digest);
    CHECK(r1.receipt_sha256 == r2.receipt_sha256);
    CHECK(r1.tensors[0].stats.sparsity > 0.2);
    CHECK(r1.tensors[0].stats.sparsity < 0.8);
    for (double v : r1.tensors[0].values) {
        CHECK(v == 0.0 || nearly(v, 4.0)); // 1 / 0.5 * 2
    }

    MergeRequest other = req;
    other.recipe.seed = 9999;
    const MergeReport r3 = merge_models(other);
    CHECK(r3.ok());
    bool differs = false;
    for (size_t i = 0; i < r1.tensors[0].values.size(); ++i) {
        if (r1.tensors[0].values[i] != r3.tensors[0].values[i]) {
            differs = true;
        }
    }
    CHECK(differs);

    // density 1 / rescale 1 is the identity delta.
    MergeRequest full = req;
    full.recipe.density = 1.0;
    full.recipe.rescale = 1.0;
    const MergeReport r4 = merge_models(full);
    CHECK(r4.ok());
    CHECK(r4.tensors[0].values == ones);
}

void test_slerp() {
    MergeRequest req;
    req.models = {model("synthetic-a", {tensor("w", {2}, {1.0, 0.0})}),
                  model("synthetic-b", {tensor("w", {2}, {0.0, 1.0})})};
    req.recipe.method = MergeMethod::Slerp;
    req.recipe.members = {mw("synthetic-a", 1.0), mw("synthetic-b", 1.0)};
    req.recipe.slerp_t = 0.5;
    const MergeReport rep = merge_models(req);
    CHECK(rep.ok());
    const double s = std::sqrt(0.5);
    CHECK(nearly(rep.tensors[0].values[0], s));
    CHECK(nearly(rep.tensors[0].values[1], s));

    // t = 0 returns the first member, t = 1 the second.
    MergeRequest ends = req;
    ends.recipe.slerp_t = 0.0;
    CHECK(nearly(merge_models(ends).tensors[0].values[0], 1.0));
    ends.recipe.slerp_t = 1.0;
    CHECK(nearly(merge_models(ends).tensors[0].values[1], 1.0));

    // Three members is refused for slerp.
    MergeRequest three = req;
    three.models.push_back(model("synthetic-c", {tensor("w", {2}, {1.0, 1.0})}));
    three.recipe.members.push_back(mw("synthetic-c", 1.0));
    CHECK(merge_models(three).status == MergeStatus::MemberCount);
}

void test_mismatch_rejections() {
    // Shape mismatch.
    {
        MergeRequest req = soup_request();
        req.models[1].tensors[0].shape = {2, 2};
        const MergeReport rep = merge_models(req);
        CHECK(rep.status == MergeStatus::ShapeMismatch);
        CHECK(std::string(rep.reason) == "RED:shape-mismatch");
        CHECK(!rep.ok());
        CHECK(verify_receipt_digest(rep));
    }
    // Missing tensor.
    {
        MergeRequest req = soup_request();
        req.models[1].tensors[0].name = "other";
        CHECK(merge_models(req).status == MergeStatus::MissingTensor);
    }
    // Extra tensor name.
    {
        MergeRequest req = soup_request();
        req.models[1].tensors.push_back(tensor("extra", {1}, {0.0}));
        CHECK(merge_models(req).status == MergeStatus::NameMismatch);
    }
    // Dtype mismatch.
    {
        MergeRequest req = soup_request();
        req.models[1].tensors[0].dtype = TensorDType::F16;
        CHECK(merge_models(req).status == MergeStatus::DtypeMismatch);
    }
    // Quantization block mismatch.
    {
        MergeRequest req;
        req.models = {model("synthetic-a", {quant_tensor("w", {64}, std::vector<double>(64, 0.5), 32, 8)}),
                      model("synthetic-b", {quant_tensor("w", {64}, std::vector<double>(64, 0.5), 16, 8)})};
        req.recipe.members = {mw("synthetic-a", 1.0), mw("synthetic-b", 1.0)};
        CHECK(merge_models(req).status == MergeStatus::QuantMismatch);

        MergeRequest good = req;
        good.models[1].tensors[0].quant_block_elems = 32;
        const MergeReport rep = merge_models(good);
        CHECK(rep.ok());
        CHECK(rep.tensors[0].dtype == TensorDType::Q8_0);
        CHECK(nearly(rep.tensors[0].values[0], 0.5));
        // Block size must divide the element count.
        MergeRequest bad = good;
        bad.models[0].tensors[0].quant_block_elems = 48;
        CHECK(merge_models(bad).status == MergeStatus::InvalidModel);
    }
    // Duplicate tensor inside one model.
    {
        MergeRequest req = soup_request();
        req.models[0].tensors.push_back(tensor("w", {3}, {0.0, 0.0, 0.0}));
        CHECK(merge_models(req).status == MergeStatus::DuplicateTensor);
    }
    // Duplicate model id.
    {
        MergeRequest req = soup_request();
        req.models[1].model_id = req.models[0].model_id;
        CHECK(merge_models(req).status == MergeStatus::DuplicateModel);
    }
    // Family / architecture mismatch.
    {
        MergeRequest req = soup_request();
        req.models[1].family = "other-family";
        CHECK(merge_models(req).status == MergeStatus::ArchitectureMismatch);
    }
    // Recipe references an unknown model.
    {
        MergeRequest req = soup_request();
        req.recipe.members[1].model_id = "ghost";
        CHECK(merge_models(req).status == MergeStatus::MissingModel);
    }
    // Model supplied but not in the recipe.
    {
        MergeRequest req = soup_request();
        req.models.push_back(model("synthetic-c", {tensor("w", {3}, {0.0, 0.0, 0.0})}));
        req.recipe.members.push_back(mw("synthetic-c", 1.0));
        req.recipe.members.pop_back();
        CHECK(merge_models(req).status == MergeStatus::InvalidRecipe);
    }
    // Invalid limits.
    {
        MergeRequest req = soup_request();
        req.limits.max_members = 0;
        CHECK(merge_models(req).status == MergeStatus::InvalidArgument);
    }
}

void test_guards() {
    // Non-finite payload.
    {
        MergeRequest req = soup_request();
        req.models[1].tensors[0].values = {3.0, 4.0, std::nan("")};
        req.models[1].tensors[0].data_sha256 = tensor_content_sha256(req.models[1].tensors[0].values);
        const MergeReport rep = merge_models(req);
        CHECK(rep.status == MergeStatus::NonFiniteTensor);
        CHECK(std::string(rep.reason) == "RED:non-finite");
    }
    // Input magnitude outside the envelope.
    {
        MergeRequest req = soup_request();
        req.models[1].tensors[0].values = {3.0, 4.0, 1.0e10};
        req.models[1].tensors[0].data_sha256 = tensor_content_sha256(req.models[1].tensors[0].values);
        CHECK(merge_models(req).status == MergeStatus::Overflow);
    }
    // Merged magnitude outside the envelope (DARE rescale amplifies).
    {
        MergeRequest req;
        req.models = {model("synthetic-base", {tensor("w", {4}, std::vector<double>(4, 0.0))}),
                      model("synthetic-a", {tensor("w", {4}, std::vector<double>(4, 1.0e9))})};
        req.recipe.method = MergeMethod::Dare;
        req.recipe.members = {mw("synthetic-base", 1.0, true), mw("synthetic-a", 1.0)};
        req.recipe.density = 1.0;
        req.recipe.rescale = 16.0;
        const MergeReport rep = merge_models(req);
        CHECK(rep.status == MergeStatus::Overflow);
        CHECK(std::string(rep.reason) == "RED:overflow");
    }
    // Declared checksum does not match the payload.
    {
        MergeRequest req = soup_request();
        req.models[0].tensors[0].data_sha256 = std::string(64, '0');
        const MergeReport rep = merge_models(req);
        CHECK(rep.status == MergeStatus::ChecksumMismatch);
        CHECK(std::string(rep.reason) == "RED:checksum-mismatch");
    }
    // Malformed declared hash is a typed NODATA.
    {
        MergeRequest req = soup_request();
        req.models[0].tensors[0].data_sha256 = "deadbeef";
        CHECK(merge_models(req).status == MergeStatus::MetadataInsufficient);
    }
    // Metadata-only descriptor (no dequantized payload).
    {
        MergeRequest req = soup_request();
        req.models[0].tensors[0].values.clear();
        req.models[0].tensors[0].data_sha256 = std::string(64, 'a');
        const MergeReport rep = merge_models(req);
        CHECK(rep.status == MergeStatus::PayloadMissing);
        CHECK(has_prefix(rep.reason, "NODATA:"));
    }
    // Rights default-deny.
    {
        MergeRequest req = soup_request();
        req.models[1].rights = RightsClass::UnknownQuarantine;
        const MergeReport rep = merge_models(req);
        CHECK(rep.status == MergeStatus::RightsQuarantined);
        CHECK(std::string(rep.reason) == "RED:rights-quarantined");
    }
    // Budget: element total and per-model tensor count.
    {
        MergeRequest req = soup_request();
        req.limits.max_total_elements = 2;
        CHECK(merge_models(req).status == MergeStatus::BudgetExceeded);
    }
    {
        MergeRequest req = soup_request();
        req.models[0].tensors.push_back(tensor("v", {1}, {0.0}));
        req.models[1].tensors.push_back(tensor("v", {1}, {0.0}));
        req.limits.max_tensors_per_model = 1;
        CHECK(merge_models(req).status == MergeStatus::BudgetExceeded);
    }
    // Payload length must match the declared shape.
    {
        MergeRequest req = soup_request();
        req.models[0].tensors[0].values = {1.0, 2.0};
        req.models[0].tensors[0].data_sha256 = tensor_content_sha256(req.models[0].tensors[0].values);
        CHECK(merge_models(req).status == MergeStatus::ShapeMismatch);
    }
    // Unknown dtype.
    {
        MergeRequest req = soup_request();
        req.models[0].tensors[0].dtype = TensorDType::Unknown;
        CHECK(merge_models(req).status == MergeStatus::UnsupportedDtype);
    }
}

void test_determinism_and_tamper() {
    MergeRequest req = soup_request();
    req.models.push_back(model("synthetic-c", {tensor("a", {2}, {1.0, -1.0}),
                                               tensor("w", {3}, {0.0, 1.0, 2.0})}));
    req.models[0].tensors.push_back(tensor("a", {2}, {1.0, 2.0}));
    req.models[1].tensors.push_back(tensor("a", {2}, {3.0, 4.0}));
    req.recipe.members.push_back(mw("synthetic-c", 2.0));
    req.recipe.method = MergeMethod::WeightedSoup;

    const MergeReport r1 = merge_models(req);
    CHECK(r1.ok());
    if (!r1.ok()) {
        return;
    }
    CHECK(r1.tensors.size() == 2);
    CHECK(r1.tensors[0].name == "a"); // sorted by name
    CHECK(r1.tensors[1].name == "w");

    // Declaration order must not change the result.
    MergeRequest reversed = req;
    std::reverse(reversed.models.begin(), reversed.models.end());
    std::reverse(reversed.recipe.members.begin(), reversed.recipe.members.end());
    const MergeReport r2 = merge_models(reversed);
    CHECK(r2.ok());
    CHECK(r2.model_digest == r1.model_digest);
    CHECK(r2.receipt_sha256 == r1.receipt_sha256);
    CHECK(r2.recipe_digest == r1.recipe_digest);
    CHECK(r2.tensors[0].values == r1.tensors[0].values);

    // Tampered payload is caught by the model digest verifier.
    MergeReport tampered = r1;
    tampered.tensors[0].values[0] += 1.0;
    CHECK(!verify_model_digest(tampered));
    CHECK(tampered.tensors[0].merged_sha256 != tensor_content_sha256(tampered.tensors[0].values));

    // Tampered digest / receipt are caught too.
    MergeReport bad_digest = r1;
    bad_digest.model_digest[0] = (bad_digest.model_digest[0] == 'a') ? 'b' : 'a';
    CHECK(!verify_model_digest(bad_digest));
    MergeReport bad_receipt = r1;
    bad_receipt.receipt_sha256 = std::string(64, '0');
    CHECK(!verify_receipt_digest(bad_receipt));
    CHECK(verify_receipt_digest(r1));

    // Recipe digest binds the exact numeric fields.
    MergeRecipe changed = req.recipe;
    changed.density = 0.75;
    CHECK(!verify_recipe_digest(changed, r1.recipe_digest));
    CHECK(canonical_recipe_digest(req.recipe) == r1.recipe_digest);
}

void test_controls() {
    MergeRequest req;
    req.models = {model("synthetic-a", {tensor("w", {2}, {2.0, 1.0})}),
                  model("synthetic-b", {tensor("w", {2}, {0.0, 3.0})})};
    req.recipe.method = MergeMethod::UniformSoup;
    req.recipe.members = {mw("synthetic-a", 1.0), mw("synthetic-b", 1.0)};
    const MergeReport rep = merge_models(req);
    CHECK(rep.ok());

    // Synthetic oracle = arithmetic mean of the two members.
    const std::vector<TensorDesc> oracle = {tensor("w", {2}, {1.0, 2.0})};
    const ControlScores scores = evaluate_controls(req, rep, oracle);
    CHECK(scores.synthetic);
    CHECK(scores.merged > 0.999);
    CHECK(scores.merged > scores.no_merge);
    CHECK(scores.merged > scores.single_best);
    CHECK(scores.merged_beats_both);
    CHECK(nearly(scores.no_merge, 0.8, 1e-6)); // [2,1] vs [1,2]

    // A refused merge has no control score.
    MergeRequest bad = req;
    bad.models[1].tensors[0].shape = {3};
    const ControlScores none = evaluate_controls(bad, merge_models(bad), oracle);
    CHECK(nearly(none.merged, 0.0));
    CHECK(!none.merged_beats_both);
}

} // namespace

int main() {
    std::printf("weight_merge synthetic suite (classical CPU, no quantum)\n");
    test_sha256_vectors();
    test_uniform_soup_exact();
    test_weighted_soup_exact();
    test_task_vector_conflict();
    test_dare_sparse_determinism();
    test_slerp();
    test_mismatch_rejections();
    test_guards();
    test_determinism_and_tamper();
    test_controls();
    std::printf("passed=%d failed=%d\n", g_tr.passed, g_tr.failed);
    return g_tr.failed == 0 ? 0 : 1;
}
