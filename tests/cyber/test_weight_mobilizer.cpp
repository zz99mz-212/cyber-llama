// Standalone C++17 deterministic unit suite for:
//   - cyber_llama::mobilize (full-weight mobilization / intervention planner)
// Zero external test framework dependencies and zero tensor payload access:
// every fixture is a metadata descriptor only.

#include "cyber_llama/weight_mobilizer.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <string>
#include <vector>

namespace {

using cyber_llama::mobilize::ArchKind;
using cyber_llama::mobilize::IntentKind;
using cyber_llama::mobilize::InterventionIntent;
using cyber_llama::mobilize::MobilizationPlan;
using cyber_llama::mobilize::MobilizationReceipt;
using cyber_llama::mobilize::MobilizationSafety;
using cyber_llama::mobilize::MobilizeStatus;
using cyber_llama::mobilize::ModelDescriptor;
using cyber_llama::mobilize::Projection;
using cyber_llama::mobilize::ResourceConstraints;
using cyber_llama::mobilize::SiteKind;
using cyber_llama::mobilize::TensorDescriptor;
using cyber_llama::mobilize::TensorDType;
using cyber_llama::mobilize::TensorRole;

using cyber_llama::mobilize::canonical_plan_json;
using cyber_llama::mobilize::compute_plan_digest;
using cyber_llama::mobilize::make_receipt;
using cyber_llama::mobilize::mobilization_safety;
using cyber_llama::mobilize::mobilize_sha256_hex;
using cyber_llama::mobilize::mobilize_status_reason;
using cyber_llama::mobilize::plan_mobilization;
using cyber_llama::mobilize::verify_plan_digest;
using cyber_llama::mobilize::verify_receipt_digest;
using cyber_llama::mobilize::weight_mobilizer_boundary_notice;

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
};

TestRunner g_tr;

#define CHECK(expr) g_tr.check((expr), #expr, __FILE__, __LINE__)
#define CHECK_MSG(expr, msg) g_tr.check((expr), #expr, __FILE__, __LINE__, (msg))

bool has_prefix(const std::string & s, const char * prefix) {
    return s.rfind(prefix, 0) == 0;
}

bool contains(const std::string & s, const char * needle) {
    return s.find(needle) != std::string::npos;
}

bool has_name(const std::vector<std::string> & v, const std::string & name) {
    return std::find(v.begin(), v.end(), name) != v.end();
}

TensorDescriptor tensor(std::string name, uint32_t layer, uint32_t rows, uint32_t cols,
                        TensorDType dtype, TensorRole role,
                        Projection projection = Projection::Any, bool expert = false) {
    TensorDescriptor t;
    t.name = std::move(name);
    t.layer = layer;
    t.rows = rows;
    t.cols = cols;
    t.dtype = dtype;
    t.role = role;
    t.projection = projection;
    t.is_moe_expert = expert;
    return t;
}

ModelDescriptor dense_model() {
    ModelDescriptor m;
    m.name = "dense-synth-4x64";
    m.kind = ArchKind::Dense;
    m.n_layers = 4;
    m.d_model = 64;
    m.vocab_size = 128;

    m.tensors.push_back(tensor("tok_embeddings.weight", 0, 128, 64, TensorDType::F16, TensorRole::Embedding));
    m.tensors.push_back(tensor("pos_embeddings.weight", 0, 128, 64, TensorDType::F16, TensorRole::Embedding));
    m.tensors.push_back(tensor("output.weight", 3, 128, 64, TensorDType::F16, TensorRole::Output));
    m.tensors.push_back(tensor("norm.weight", 3, 1, 64, TensorDType::F32, TensorRole::Norm));

    for (uint32_t l = 0; l < m.n_layers; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        m.tensors.push_back(tensor(p + "attn_q.weight", l, 64, 64, TensorDType::F16, TensorRole::Attention, Projection::Q));
        m.tensors.push_back(tensor(p + "attn_k.weight", l, 32, 64, TensorDType::F16, TensorRole::Attention, Projection::K));
        m.tensors.push_back(tensor(p + "attn_v.weight", l, 32, 64, TensorDType::F16, TensorRole::Attention, Projection::V));
        m.tensors.push_back(tensor(p + "attn_o.weight", l, 64, 64, TensorDType::F16, TensorRole::Attention, Projection::O));
        m.tensors.push_back(tensor(p + "ffn_gate.weight", l, 128, 64, TensorDType::F16, TensorRole::Ffn, Projection::Gate));
        m.tensors.push_back(tensor(p + "ffn_up.weight", l, 128, 64, TensorDType::F16, TensorRole::Ffn, Projection::Up));
        m.tensors.push_back(tensor(p + "ffn_down.weight", l, 64, 128, TensorDType::F16, TensorRole::Ffn, Projection::Down));
    }
    return m;
}

ModelDescriptor moe_model(bool with_router) {
    ModelDescriptor m;
    m.name = "moe-synth-2x64";
    m.kind = ArchKind::Moe;
    m.n_layers = 2;
    m.d_model = 64;
    m.vocab_size = 0;

    for (uint32_t l = 0; l < m.n_layers; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        m.tensors.push_back(tensor(p + "attn_q.weight", l, 64, 64, TensorDType::F16, TensorRole::Attention));
        m.tensors.push_back(tensor(p + "attn_o.weight", l, 64, 64, TensorDType::F16, TensorRole::Attention));
        if (with_router) {
            m.tensors.push_back(tensor(p + "ffn_router.weight", l, 8, 64, TensorDType::F16, TensorRole::Router));
        }
        m.tensors.push_back(tensor(p + "ffn_expert.w1", l, 128, 64, TensorDType::F16, TensorRole::Ffn, Projection::Any, true));
        m.tensors.push_back(tensor(p + "ffn_expert.w2", l, 64, 128, TensorDType::F16, TensorRole::Ffn, Projection::Any, true));
    }
    return m;
}

ModelDescriptor hybrid_model(bool mixed) {
    ModelDescriptor m;
    m.name = "hybrid-quant-synth-2x64";
    m.kind = ArchKind::HybridQuant;
    m.n_layers = 2;
    m.d_model = 64;
    m.vocab_size = 0;

    for (uint32_t l = 0; l < m.n_layers; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        m.tensors.push_back(tensor(p + "attn_q.weight", l, 64, 64, TensorDType::F16, TensorRole::Attention));
        m.tensors.push_back(tensor(p + "attn_o.weight", l, 64, 64, TensorDType::F16, TensorRole::Attention));
        m.tensors.push_back(tensor(p + "ffn_gate.weight", l, 128, 64,
                                   mixed ? TensorDType::Q8_0 : TensorDType::F16, TensorRole::Ffn,
                                   Projection::Gate));
        m.tensors.push_back(tensor(p + "ffn_down.weight", l, 64, 128,
                                   mixed ? TensorDType::Q8_0 : TensorDType::Q8_0, TensorRole::Ffn,
                                   Projection::Down));
    }
    return m;
}

ResourceConstraints big_budget() {
    ResourceConstraints c;
    c.max_total_bytes = 1ULL << 30;
    c.max_host_bytes = 1ULL << 30;
    c.max_vram_bytes = 64ULL << 20;
    c.vram_usable_permille = 1000;
    c.max_active_sites = 64;
    return c;
}

InterventionIntent intent(IntentKind kind, std::string name, SiteKind site,
                          uint32_t first, uint32_t last) {
    InterventionIntent in;
    in.kind = kind;
    in.name = std::move(name);
    in.site = site;
    in.layer_first = first;
    in.layer_last = last;
    return in;
}

std::vector<InterventionIntent> dense_intents() {
    std::vector<InterventionIntent> v;
    InterventionIntent steer = intent(IntentKind::Steering, "steer-o", SiteKind::AttentionO, 0, 3);
    steer.strength = 1.5;
    v.push_back(steer);
    InterventionIntent adapter = intent(IntentKind::Adapter, "adapter-down", SiteKind::FfnDown, 0, 3);
    adapter.rank = 8;
    v.push_back(adapter);
    InterventionIntent dola = intent(IntentKind::DoLa, "dola-o", SiteKind::AttentionO, 0, 1);
    dola.strength = 0.5;
    v.push_back(dola);
    return v;
}

void expect_status(const MobilizationPlan & plan, MobilizeStatus status, const char * prefix) {
    CHECK_MSG(plan.status == status,
              std::string("status=") + mobilize_status_reason(plan.status) +
              " reason=" + plan.reason);
    CHECK_MSG(has_prefix(plan.reason, prefix), plan.reason);
    // A refusal is still a sealed, attributable artifact.
    CHECK(verify_plan_digest(plan));
}

// -----------------------------------------------------------------------------

void test_sha_and_boundary() {
    CHECK(mobilize_sha256_hex("") ==
          "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
    CHECK(mobilize_sha256_hex("abc") ==
          "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
    CHECK(mobilize_sha256_hex("abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq") ==
          "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1");

    const MobilizationSafety s = mobilization_safety();
    CHECK(!s.reads_tensor_payloads);
    CHECK(!s.writes_model_files);
    CHECK(!s.performs_io);
    CHECK(!s.network_egress);
    CHECK(!s.reads_secrets);
    CHECK(!s.quantum_acceleration);

    const std::string notice = weight_mobilizer_boundary_notice();
    CHECK(contains(notice, "no quantum"));
    CHECK(contains(notice, "metadata only"));
    CHECK(contains(notice, "secret"));
}

void test_dense_valid_plan() {
    const ModelDescriptor m = dense_model();
    const ResourceConstraints c = big_budget();
    const std::vector<InterventionIntent> intents = dense_intents();

    const MobilizationPlan plan = plan_mobilization(m, c, intents);
    CHECK(plan.status == MobilizeStatus::Ok);
    CHECK(plan.reason == "OK");
    CHECK(plan.within_budget);
    CHECK(plan.windows.size() == 3u);
    // Projection-tagged windows: 4 attention-O (steering) + 4 FFN-down
    // (adapter) + 2 attention-O (DoLa, subset of the first window) -> 8.
    CHECK(plan.targeted_tensors == 8u);
    CHECK(plan.quantized_tensors == 0u);
    CHECK(plan.kv_bytes_per_token == 0u);
    CHECK(plan.digest.size() == 64u);
    CHECK(verify_plan_digest(plan));
    CHECK(plan.host_bytes == plan.weight_bytes + plan.intervention_bytes);
    CHECK(plan.total_bytes == plan.host_bytes + plan.kv_bytes_per_token);
    CHECK(plan.usable_budget_bytes == c.max_total_bytes);
    CHECK(has_name(plan.prohibited_sites, "embedding"));
    CHECK(has_name(plan.prohibited_sites, "output"));
    CHECK(has_name(plan.prohibited_sites, "norm"));
    CHECK(plan.allowed_overrides.empty());

    CHECK(plan.windows[0].site == SiteKind::AttentionO);
    CHECK(plan.windows[0].tensor_names.size() == 4u);
    CHECK(plan.windows[1].tensor_names.size() == 4u);
    CHECK(plan.windows[2].tensor_names.size() == 2u);

    const MobilizationPlan plan2 = plan_mobilization(m, c, intents);
    CHECK(plan.canonical_json == plan2.canonical_json);
    CHECK(plan.digest == plan2.digest);
    CHECK(plan.digest == compute_plan_digest(plan));

    const MobilizationReceipt receipt = make_receipt(plan);
    CHECK(receipt.plan_digest == plan.digest);
    CHECK(receipt.windows == 3u);
    CHECK(receipt.budget_ok);
    CHECK(receipt.digest.size() == 64u);
    CHECK(verify_receipt_digest(receipt));
}

void test_shape_and_dtype_rejections() {
    const ResourceConstraints c = big_budget();

    {
        // Adapter rank exceeds the attention-K row count.
        ModelDescriptor m = dense_model();
        std::vector<InterventionIntent> v;
        InterventionIntent in = intent(IntentKind::Adapter, "bad-rank", SiteKind::AttentionK, 0, 0);
        in.rank = 40;
        v.push_back(in);
        expect_status(plan_mobilization(m, c, v), MobilizeStatus::ShapeMismatch,
                      "RED:shape-mismatch");
    }
    {
        // Unknown dtype is unsupported, never silently assumed.
        ModelDescriptor m = dense_model();
        m.tensors[0].dtype = TensorDType::Unknown;
        expect_status(plan_mobilization(m, c, dense_intents()), MobilizeStatus::UnsupportedDtype,
                      "RED:unsupported-dtype");
    }
    {
        // Quant block misalignment (Q4_K needs cols % 256 == 0).
        ModelDescriptor m = dense_model();
        m.tensors[4].dtype = TensorDType::Q4_K;
        expect_status(plan_mobilization(m, c, dense_intents()), MobilizeStatus::ShapeMismatch,
                      "RED:shape-mismatch");
    }
    {
        ModelDescriptor m = dense_model();
        m.tensors[4].projection = Projection::Gate; // attention tensor tagged as FFN gate
        expect_status(plan_mobilization(m, c, dense_intents()),
                      MobilizeStatus::InvalidDescriptor, "RED:invalid-descriptor");
    }
    {
        // Unknown tensor geometry is typed NODATA.
        ModelDescriptor m = dense_model();
        m.tensors[4].rows = 0;
        expect_status(plan_mobilization(m, c, dense_intents()), MobilizeStatus::MetadataInsufficient,
                      "NODATA:insufficient-metadata");
    }
    {
        ModelDescriptor m = dense_model();
        m.tensors.push_back(m.tensors[0]);
        expect_status(plan_mobilization(m, c, dense_intents()), MobilizeStatus::DuplicateTensor,
                      "RED:duplicate-tensor");
    }
    {
        // Descriptor has no tensors at all.
        ModelDescriptor m = dense_model();
        m.tensors.clear();
        expect_status(plan_mobilization(m, c, dense_intents()), MobilizeStatus::MetadataInsufficient,
                      "NODATA:insufficient-metadata");
    }
    {
        // Embedding/output metadata is required when those tensors exist.
        ModelDescriptor m = dense_model();
        m.vocab_size = 0;
        expect_status(plan_mobilization(m, c, dense_intents()), MobilizeStatus::MetadataInsufficient,
                      "NODATA:insufficient-metadata");
    }
    {
        ModelDescriptor m = dense_model();
        m.tensors[2].rows = 64; // output head does not match vocab
        expect_status(plan_mobilization(m, c, dense_intents()), MobilizeStatus::ShapeMismatch,
                      "RED:shape-mismatch");
    }
    {
        ModelDescriptor m = dense_model();
        m.tensors[3].cols = 32; // norm is not d_model wide
        expect_status(plan_mobilization(m, c, dense_intents()), MobilizeStatus::ShapeMismatch,
                      "RED:shape-mismatch");
    }
}

void test_quantization() {
    const ResourceConstraints c = big_budget();
    {
        std::vector<InterventionIntent> v;
        InterventionIntent in = intent(IntentKind::QuantizationBudget, "q3", SiteKind::FfnGate, 0, 0);
        in.target_bits = 3;
        v.push_back(in);
        expect_status(plan_mobilization(dense_model(), c, v),
                      MobilizeStatus::UnsupportedQuantization, "RED:unsupported-quantization");
    }
    {
        // 16-bit target on an F16 tensor is not a reduction.
        std::vector<InterventionIntent> v;
        InterventionIntent in = intent(IntentKind::QuantizationBudget, "q16", SiteKind::FfnGate, 0, 0);
        in.target_bits = 16;
        v.push_back(in);
        expect_status(plan_mobilization(dense_model(), c, v),
                      MobilizeStatus::UnsupportedQuantization, "RED:unsupported-quantization");
    }
    {
        // HybridQuant with a real 8-bit -> 4-bit reduction.
        const ModelDescriptor m = hybrid_model(true);
        std::vector<InterventionIntent> v;
        InterventionIntent in = intent(IntentKind::QuantizationBudget, "q4-ffn", SiteKind::FfnGate, 0, 1);
        in.target_bits = 4;
        v.push_back(in);
        const MobilizationPlan plan = plan_mobilization(m, c, v);
        CHECK(plan.status == MobilizeStatus::Ok);
        CHECK(plan.quantized_tensors == 2u);
        CHECK(plan.quant_savings_bytes > 0u);
        CHECK(plan.windows.size() == 1u);
        CHECK(plan.windows[0].estimated_bytes == 0u);
        CHECK(verify_plan_digest(plan));
    }
    {
        // HybridQuant descriptor without the quantized half is NODATA.
        ModelDescriptor m = hybrid_model(true);
        for (TensorDescriptor & t : m.tensors) {
            t.dtype = TensorDType::F16;
        }
        expect_status(plan_mobilization(m, c, {}), MobilizeStatus::MetadataInsufficient,
                      "NODATA:insufficient-metadata");
    }
    {
        // HybridQuant descriptor without the plain half is NODATA.
        ModelDescriptor m = hybrid_model(true);
        for (TensorDescriptor & t : m.tensors) {
            t.dtype = TensorDType::Q8_0;
        }
        expect_status(plan_mobilization(m, c, {}), MobilizeStatus::MetadataInsufficient,
                      "NODATA:insufficient-metadata");
    }
    {
        // Allowed-dtype allow-list is enforced against the descriptor.
        ResourceConstraints narrow = big_budget();
        narrow.allowed_dtypes = {TensorDType::F32};
        expect_status(plan_mobilization(dense_model(), narrow, {}),
                      MobilizeStatus::UnsupportedDtype, "RED:unsupported-dtype");
    }
}

void test_forbidden_sites_and_overrides() {
    const ResourceConstraints c = big_budget();
    {
        std::vector<InterventionIntent> v;
        v.push_back(intent(IntentKind::Steering, "norm-steer", SiteKind::Norm, 3, 3));
        expect_status(plan_mobilization(dense_model(), c, v), MobilizeStatus::ForbiddenSite,
                      "RED:forbidden-site");
    }
    {
        std::vector<InterventionIntent> v;
        v.push_back(intent(IntentKind::Cfg, "out-cfg", SiteKind::Output, 3, 3));
        expect_status(plan_mobilization(dense_model(), c, v), MobilizeStatus::ForbiddenSite,
                      "RED:forbidden-site");
    }
    {
        InterventionIntent bridge = intent(IntentKind::EmbeddingBridge, "bridge", SiteKind::Embedding, 0, 0);
        bridge.bridge_source = "tok_embeddings.weight";
        bridge.bridge_target = "pos_embeddings.weight";
        expect_status(plan_mobilization(dense_model(), c, {bridge}), MobilizeStatus::ForbiddenSite,
                      "RED:forbidden-site");
    }
    {
        // Explicit operator override makes the same norm site admissible.
        ResourceConstraints allow = big_budget();
        allow.allow_norm_sites = true;
        std::vector<InterventionIntent> v;
        v.push_back(intent(IntentKind::Steering, "norm-steer", SiteKind::Norm, 3, 3));
        const MobilizationPlan plan = plan_mobilization(dense_model(), allow, v);
        CHECK(plan.status == MobilizeStatus::Ok);
        CHECK(has_name(plan.allowed_overrides, "norm:explicit"));
        CHECK(!has_name(plan.prohibited_sites, "norm"));
    }
    {
        ResourceConstraints allow = big_budget();
        allow.allow_output_sites = true;
        std::vector<InterventionIntent> v;
        v.push_back(intent(IntentKind::Cfg, "out-cfg", SiteKind::Output, 3, 3));
        CHECK(plan_mobilization(dense_model(), allow, v).status == MobilizeStatus::Ok);
    }
    {
        ResourceConstraints allow = big_budget();
        allow.allow_embedding_sites = true;
        InterventionIntent bridge = intent(IntentKind::EmbeddingBridge, "bridge", SiteKind::Embedding, 0, 0);
        bridge.bridge_source = "tok_embeddings.weight";
        bridge.bridge_target = "pos_embeddings.weight";
        const MobilizationPlan plan = plan_mobilization(dense_model(), allow, {bridge});
        CHECK(plan.status == MobilizeStatus::Ok);
        CHECK(plan.windows.size() == 1u);
        CHECK(plan.windows[0].tensor_names.size() == 2u);
        CHECK(plan.windows[0].estimated_bytes == 256u); // d_model * 4
    }
    {
        ResourceConstraints allow = big_budget();
        allow.allow_embedding_sites = true;
        InterventionIntent bridge = intent(IntentKind::EmbeddingBridge, "bridge", SiteKind::Embedding, 0, 0);
        bridge.bridge_source = "tok_embeddings.weight";
        bridge.bridge_target = "does-not-exist";
        expect_status(plan_mobilization(dense_model(), allow, {bridge}),
                      MobilizeStatus::MetadataInsufficient, "NODATA:insufficient-metadata");
    }
    {
        ResourceConstraints allow = big_budget();
        allow.allow_embedding_sites = true;
        InterventionIntent bridge = intent(IntentKind::EmbeddingBridge, "bridge", SiteKind::Embedding, 0, 0);
        bridge.bridge_source = "tok_embeddings.weight";
        bridge.bridge_target = "blk.0.attn_q.weight";
        expect_status(plan_mobilization(dense_model(), allow, {bridge}),
                      MobilizeStatus::ShapeMismatch, "RED:shape-mismatch");
    }
}

void test_moe_arch() {
    const ResourceConstraints c = big_budget();
    {
        std::vector<InterventionIntent> v;
        v.push_back(intent(IntentKind::Steering, "router-steer", SiteKind::Router, 0, 1));
        const MobilizationPlan plan = plan_mobilization(moe_model(true), c, v);
        CHECK(plan.status == MobilizeStatus::Ok);
        CHECK(plan.windows.size() == 1u);
        CHECK(plan.windows[0].site == SiteKind::Router);
        CHECK(plan.windows[0].tensor_names.size() == 2u);
    }
    {
        // Router site is meaningless on a dense architecture.
        std::vector<InterventionIntent> v;
        v.push_back(intent(IntentKind::Steering, "router-steer", SiteKind::Router, 0, 1));
        expect_status(plan_mobilization(dense_model(), c, v),
                      MobilizeStatus::UnsupportedArchitecture, "RED:unsupported-architecture");
    }
    {
        // MoE declared but router metadata absent.
        expect_status(plan_mobilization(moe_model(false), c, {}),
                      MobilizeStatus::MetadataInsufficient, "NODATA:insufficient-metadata");
    }
    {
        // Dense descriptor carrying MoE tensors is inconsistent.
        ModelDescriptor m = dense_model();
        m.tensors.push_back(tensor("blk.0.router.weight", 0, 8, 64, TensorDType::F16, TensorRole::Router));
        expect_status(plan_mobilization(m, c, {}), MobilizeStatus::InvalidDescriptor,
                      "RED:invalid-descriptor");
    }
}

void test_budget_fail_closed() {
    const ModelDescriptor m = dense_model();
    const std::vector<InterventionIntent> intents = dense_intents();
    {
        ResourceConstraints c = big_budget();
        c.max_total_bytes = 0;
        expect_status(plan_mobilization(m, c, intents), MobilizeStatus::MetadataInsufficient,
                      "NODATA:insufficient-metadata");
    }
    {
        ResourceConstraints c = big_budget();
        c.max_host_bytes = 0;
        expect_status(plan_mobilization(m, c, intents), MobilizeStatus::MetadataInsufficient,
                      "NODATA:insufficient-metadata");
    }
    {
        ResourceConstraints c = big_budget();
        c.max_vram_bytes = 0;
        expect_status(plan_mobilization(m, c, intents), MobilizeStatus::MetadataInsufficient,
                      "NODATA:insufficient-metadata");
    }
    {
        ResourceConstraints c = big_budget();
        c.max_total_bytes = 1024;
        expect_status(plan_mobilization(m, c, intents), MobilizeStatus::BudgetExceeded,
                      "RED:budget-exceeded");
    }
    {
        ResourceConstraints c = big_budget();
        c.reserve_bytes = c.max_total_bytes;
        expect_status(plan_mobilization(m, c, intents), MobilizeStatus::BudgetExceeded,
                      "RED:budget-exceeded");
    }
    {
        ResourceConstraints c = big_budget();
        c.max_active_sites = 2;
        const MobilizationPlan plan = plan_mobilization(m, c, intents);
        expect_status(plan, MobilizeStatus::BudgetExceeded, "RED:budget-exceeded");
        CHECK(contains(plan.reason, "active-sites"));
    }
    {
        ResourceConstraints c = big_budget();
        c.vram_usable_permille = 0;
        expect_status(plan_mobilization(m, c, intents), MobilizeStatus::InvalidArgument,
                      "RED:invalid-argument");
    }
    {
        // KV policy: 4 layers x 64 d_model x 2 (K,V) x 8 bits = 512 bytes/token.
        std::vector<InterventionIntent> v;
        InterventionIntent kv = intent(IntentKind::KvPolicy, "kv8", SiteKind::KvCache, 0, 3);
        kv.kv_bits = 8;
        v.push_back(kv);
        const MobilizationPlan plan = plan_mobilization(m, big_budget(), v);
        CHECK(plan.status == MobilizeStatus::Ok);
        CHECK(plan.kv_bytes_per_token == 512u);
        CHECK(plan.vram_bytes == 512u);

        ResourceConstraints tight = big_budget();
        tight.max_vram_bytes = 128;
        expect_status(plan_mobilization(m, tight, v), MobilizeStatus::BudgetExceeded,
                      "RED:budget-exceeded");
    }
}

void test_intent_rules() {
    const ModelDescriptor m = dense_model();
    const ResourceConstraints c = big_budget();
    {
        InterventionIntent in = intent(IntentKind::Steering, "bad-span", SiteKind::AttentionO, 3, 2);
        expect_status(plan_mobilization(m, c, {in}), MobilizeStatus::InvalidArgument,
                      "RED:invalid-argument");
    }
    {
        InterventionIntent in = intent(IntentKind::Steering, "bad-strength", SiteKind::AttentionO, 0, 0);
        in.strength = 9.0;
        expect_status(plan_mobilization(m, c, {in}), MobilizeStatus::InvalidArgument,
                      "RED:invalid-argument");
    }
    {
        InterventionIntent in = intent(IntentKind::Steering, "nan-strength", SiteKind::AttentionO, 0, 0);
        in.strength = std::numeric_limits<double>::quiet_NaN();
        expect_status(plan_mobilization(m, c, {in}), MobilizeStatus::InvalidArgument,
                      "RED:invalid-argument");
    }
    {
        InterventionIntent in = intent(IntentKind::Adapter, "no-rank", SiteKind::FfnUp, 0, 0);
        expect_status(plan_mobilization(m, c, {in}), MobilizeStatus::InvalidArgument,
                      "RED:invalid-argument");
    }
    {
        InterventionIntent in = intent(IntentKind::KvPolicy, "kv7", SiteKind::KvCache, 0, 3);
        in.kv_bits = 7;
        expect_status(plan_mobilization(m, c, {in}),
                      MobilizeStatus::UnsupportedQuantization, "RED:unsupported-quantization");
    }
    {
        InterventionIntent in = intent(IntentKind::Steering, "layer-oob", SiteKind::AttentionO, 0, 4);
        expect_status(plan_mobilization(m, c, {in}), MobilizeStatus::InvalidArgument,
                      "RED:invalid-argument");
    }
    {
        std::vector<InterventionIntent> v;
        v.push_back(intent(IntentKind::Steering, "same", SiteKind::AttentionO, 0, 0));
        v.push_back(intent(IntentKind::DoLa, "same", SiteKind::AttentionO, 0, 0));
        expect_status(plan_mobilization(m, c, v), MobilizeStatus::InvalidArgument,
                      "RED:invalid-argument");
    }
    {
        std::vector<InterventionIntent> v;
        InterventionIntent a = intent(IntentKind::KvPolicy, "kv-a", SiteKind::KvCache, 0, 3);
        a.kv_bits = 8;
        InterventionIntent b = intent(IntentKind::KvPolicy, "kv-b", SiteKind::KvCache, 0, 3);
        b.kv_bits = 16;
        v.push_back(a);
        v.push_back(b);
        expect_status(plan_mobilization(m, c, v), MobilizeStatus::InvalidArgument,
                      "RED:invalid-argument");
    }
    {
        // A site with no matching tensor metadata is NODATA, not a silent no-op.
        ModelDescriptor no_ffn = dense_model();
        no_ffn.tensors.erase(
            std::remove_if(no_ffn.tensors.begin(), no_ffn.tensors.end(),
                           [](const TensorDescriptor & t) { return t.role == TensorRole::Ffn; }),
            no_ffn.tensors.end());
        std::vector<InterventionIntent> v;
        v.push_back(intent(IntentKind::Adapter, "adapter", SiteKind::FfnUp, 0, 0));
        v[0].rank = 4;
        expect_status(plan_mobilization(no_ffn, c, v), MobilizeStatus::MetadataInsufficient,
                      "NODATA:insufficient-metadata");
    }
}

void test_determinism_and_tamper() {
    const ModelDescriptor m = dense_model();
    const ResourceConstraints c = big_budget();
    const MobilizationPlan plan = plan_mobilization(m, c, dense_intents());

    CHECK(plan.status == MobilizeStatus::Ok);
    CHECK(plan.digest == compute_plan_digest(plan));
    CHECK(plan.canonical_json == canonical_plan_json(plan));

    MobilizationPlan tampered_cost = plan;
    tampered_cost.total_bytes += 1;
    CHECK(!verify_plan_digest(tampered_cost));
    CHECK(canonical_plan_json(tampered_cost) != plan.canonical_json);

    MobilizationPlan tampered_window = plan;
    tampered_window.windows[0].tensor_names[0] = "evil.weight";
    CHECK(!verify_plan_digest(tampered_window));

    MobilizationPlan tampered_status = plan;
    tampered_status.status = MobilizeStatus::TamperDetected;
    CHECK(!verify_plan_digest(tampered_status));

    MobilizationReceipt receipt = make_receipt(plan);
    CHECK(verify_receipt_digest(receipt));
    receipt.total_bytes += 1;
    CHECK(!verify_receipt_digest(receipt));
    CHECK(receipt.digest != plan.digest);
}

} // namespace

int main() {
    test_sha_and_boundary();
    test_dense_valid_plan();
    test_shape_and_dtype_rejections();
    test_quantization();
    test_forbidden_sites_and_overrides();
    test_moe_arch();
    test_budget_fail_closed();
    test_intent_rules();
    test_determinism_and_tamper();

    std::printf("test_weight_mobilizer: %d passed, %d failed\n", g_tr.passed, g_tr.failed);
    return g_tr.failed == 0 ? 0 : 1;
}
