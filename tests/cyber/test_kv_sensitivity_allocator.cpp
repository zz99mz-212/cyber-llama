// Standalone C++17 unit test for the deterministic sensitivity-aware
// mixed-precision / bit-rate KV allocator (R204). Zero external test framework
// dependencies.
//
// SYNTHETIC fixtures only: the error-vs-rate curves are hand-written models, not
// measurements from a real model or a live benchmark. The allocator is
// classical CPU code; nothing here claims quantum advantage.

#include "cyber_llama/kv_sensitivity_allocator.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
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
};

TestRunner g_tr;

#define CHECK(expr) g_tr.check((expr), #expr, __FILE__, __LINE__)
#define CHECK_MSG(expr, msg) g_tr.check((expr), #expr, __FILE__, __LINE__, (msg))

using namespace cyber_llama::kvsens;

KvErrorCurve exp_curve(double scale, double exponent = 0.45, double floor = 0.0) {
    KvErrorCurve c;
    c.kind = KvErrorCurveKind::Exponential;
    c.residual_floor = floor;
    c.scale = scale;
    c.exponent = exponent;
    return c;
}

KvErrorCurve power_curve(double scale, double exponent = 1.0) {
    KvErrorCurve c;
    c.kind = KvErrorCurveKind::PowerLaw;
    c.scale = scale;
    c.exponent = exponent;
    return c;
}

KvBlock make_block(uint32_t i, double scale, double attn, double fisher,
                   uint64_t elements = 4096) {
    KvBlock b;
    b.id.layer = 1;
    b.id.head = i % 4;
    b.id.kind = (i % 2) ? KvBlockKind::Value : KvBlockKind::Key;
    b.id.block = i;
    b.elements = elements;
    b.sensitivity.attention_mass = attn;
    b.sensitivity.query_norm = 1.0 + 4.0 * attn;
    b.sensitivity.fisher_diagonal = fisher;
    b.sensitivity.salience = attn;
    b.curve = exp_curve(scale);
    b.constraints.min_bits = 2;
    b.constraints.max_bits = 8;
    return b;
}

KvAllocatorConfig base_cfg(uint64_t budget) {
    KvAllocatorConfig c;
    c.total_byte_budget = budget;
    c.method = KvAllocMethod::Lagrangian;
    c.sensitive_threshold = 0.50;
    c.sensitive_min_bits = 0; // protection off unless a test enables it
    c.base_weight = 1.0;
    c.sensitivity_gain = 4.0;
    c.seed = 0x123456789ABCDEF0ULL;
    return c;
}

std::vector<KvBlock> varying_blocks(uint32_t n) {
    std::vector<KvBlock> blocks;
    for (uint32_t i = 0; i < n; ++i) {
        const double t = n > 1 ? static_cast<double>(i) / static_cast<double>(n - 1) : 0.0;
        blocks.push_back(make_block(i, 0.05 + 0.45 * t, t, 8.0 * t * t));
    }
    return blocks;
}

std::vector<KvBlock> homogeneous_blocks(uint32_t n) {
    std::vector<KvBlock> blocks;
    for (uint32_t i = 0; i < n; ++i) {
        blocks.push_back(make_block(i, 1.0, 0.5, 1.0));
    }
    return blocks;
}

std::string reason_of(const KvAllocPlan & p) {
    return p.reason != nullptr ? std::string(p.reason) : std::string();
}

bool approx(double a, double b, double tol = 1e-9) {
    return std::fabs(a - b) <= tol;
}

uint64_t sum_min_bytes(const std::vector<KvBlock> & blocks) {
    uint64_t total = 0;
    for (const KvBlock & b : blocks) {
        total += (b.elements * b.constraints.min_bits + 7u) / 8u + b.overhead_bytes;
    }
    return total;
}

// -----------------------------------------------------------------------------

void test_sha_and_importance() {
    CHECK(sha256_hex("") ==
          "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
    CHECK(sha256_hex("abc") ==
          "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");

    uint8_t digest[32];
    const char * msg = "abc";
    sha256_bytes(reinterpret_cast<const uint8_t *>(msg), 3, digest);
    CHECK(hex_digest(digest) == sha256_hex("abc"));
    CHECK(sha256_hex("abc") == sha256_hex("abc"));
    CHECK(sha256_hex("abc") != sha256_hex("abd"));

    KvImportanceWeights w;
    KvSensitivityMetrics low;
    KvSensitivityMetrics high;
    high.attention_mass = 1.0;
    high.query_norm = 9.0;
    high.fisher_diagonal = 9.0;
    high.salience = 1.0;
    const double il = kv_combined_importance(low, w);
    const double ih = kv_combined_importance(high, w);
    CHECK(il >= 0.0 && il <= 1.0);
    CHECK(ih >= 0.0 && ih <= 1.0);
    CHECK(ih > il);
    CHECK(approx(kv_combined_importance(low, w), 0.0));

    CHECK(kv_sensitivity_valid(high));
    const char * reason = "OK";
    KvSensitivityMetrics bad = high;
    bad.attention_mass = 1.5;
    CHECK(!kv_sensitivity_valid(bad, &reason));
    CHECK(std::string(reason) == "NODATA:invalid-input");
    bad = high;
    bad.fisher_diagonal = std::nan("");
    CHECK(!kv_sensitivity_valid(bad, &reason));
    CHECK(std::string(reason) == "NODATA:non-finite");
}

void test_nodata_inputs() {
    const KvAllocatorConfig cfg = base_cfg(1u << 20);

    std::vector<KvBlock> empty;
    KvAllocPlan p = kv_allocate(empty, cfg);
    CHECK(p.status == KvAllocStatus::NoDataMissing);
    CHECK(reason_of(p) == "NODATA:missing-block");
    CHECK(kv_alloc_integrity_status(p) == KvAllocStatus::Ok); // digest still self-consistent

    std::vector<KvBlock> blocks{make_block(0, 1.0, 0.5, 1.0)};
    blocks[0].present = false;
    p = kv_allocate(blocks, cfg);
    CHECK(p.status == KvAllocStatus::NoDataMissing);

    blocks = {make_block(0, 1.0, 0.5, 1.0)};
    blocks[0].elements = 0;
    p = kv_allocate(blocks, cfg);
    CHECK(p.status == KvAllocStatus::NoDataInvalid);

    blocks = {make_block(0, 1.0, 0.5, 1.0)};
    blocks[0].sensitivity.attention_mass = std::nan("");
    p = kv_allocate(blocks, cfg);
    CHECK(p.status == KvAllocStatus::NoDataNonFinite);
    CHECK(reason_of(p) == "NODATA:non-finite");

    blocks = {make_block(0, 1.0, 0.5, 1.0)};
    blocks[0].curve = KvErrorCurve{}; // Tabulated with no points
    blocks[0].curve.kind = KvErrorCurveKind::Tabulated;
    p = kv_allocate(blocks, cfg);
    CHECK(p.status == KvAllocStatus::NoDataInvalid);

    blocks = {make_block(0, 1.0, 0.5, 1.0), make_block(0, 1.0, 0.5, 1.0)};
    p = kv_allocate(blocks, cfg);
    CHECK(p.status == KvAllocStatus::NoDataInvalid); // duplicate identity
}

void test_impossible_budget() {
    const std::vector<KvBlock> blocks = homogeneous_blocks(4);
    const uint64_t minimum = sum_min_bytes(blocks);
    CHECK(minimum > 0);

    KvAllocatorConfig cfg = base_cfg(minimum - 1);
    KvAllocPlan p = kv_allocate(blocks, cfg);
    CHECK(p.status == KvAllocStatus::RedImpossibleBudget);
    CHECK(reason_of(p) == "RED:impossible-budget");
    CHECK(p.allocations.empty());

    cfg.total_byte_budget = 0;
    p = kv_allocate(blocks, cfg);
    CHECK(p.status == KvAllocStatus::RedImpossibleBudget);

    cfg.total_byte_budget = minimum;
    p = kv_allocate(blocks, cfg);
    CHECK(p.status == KvAllocStatus::Ok);
    for (const KvBlockAllocation & a : p.allocations) {
        CHECK(a.bits == 2);
    }
}

void test_pinned_sensitive_and_constraints() {
    KvAllocatorConfig cfg = base_cfg(1u << 20);
    cfg.sensitive_threshold = 0.50;
    cfg.sensitive_min_bits = 6;

    std::vector<KvBlock> blocks;
    KvBlock pinned = make_block(0, 1.0, 0.5, 1.0);
    pinned.constraints.pinned = true;
    pinned.constraints.pinned_bits = 8;
    blocks.push_back(pinned);

    KvBlock ladder = make_block(1, 1.0, 0.2, 0.2);
    ladder.constraints.min_bits = 4;
    ladder.constraints.max_bits = 6;
    ladder.constraints.allowed_bits = {4, 6};
    blocks.push_back(ladder);

    KvBlock sensitive = make_block(2, 1.0, 1.0, 10.0);
    blocks.push_back(sensitive);

    KvAllocPlan p = kv_allocate(blocks, cfg);
    CHECK(p.status == KvAllocStatus::Ok);
    CHECK(p.allocations.size() == 3);
    CHECK(p.allocations[0].pinned);
    CHECK(p.allocations[0].bits == 8);
    CHECK(p.allocations[1].bits == 4 || p.allocations[1].bits == 6);
    CHECK(p.allocations[1].bits >= 4 && p.allocations[1].bits <= 6);
    CHECK(p.allocations[2].bits >= 6);

    // Pinned width outside [min, max] is a contradiction.
    std::vector<KvBlock> bad = {make_block(0, 1.0, 0.5, 1.0)};
    bad[0].constraints.pinned = true;
    bad[0].constraints.pinned_bits = 1;
    p = kv_allocate(bad, cfg);
    CHECK(p.status == KvAllocStatus::RedConstraintConflict);
    CHECK(reason_of(p) == "RED:constraint-conflict");

    // Quantization ladder with nothing inside [min, max] is a contradiction.
    bad = {make_block(0, 1.0, 0.5, 1.0)};
    bad[0].constraints.min_bits = 4;
    bad[0].constraints.allowed_bits = {3};
    p = kv_allocate(bad, cfg);
    CHECK(p.status == KvAllocStatus::RedConstraintConflict);

    // Byte ceiling below every rung is a contradiction.
    bad = {make_block(0, 1.0, 0.5, 1.0)};
    bad[0].constraints.max_bytes = 8;
    p = kv_allocate(bad, cfg);
    CHECK(p.status == KvAllocStatus::RedConstraintConflict);
}

void test_beats_uniform_and_random() {
    const std::vector<KvBlock> blocks = varying_blocks(8);
    // 8 blocks * 4096 elements * 4 bits / 8 = 16384 bytes: exactly 4 bits each.
    KvAllocatorConfig cfg = base_cfg(16384);

    const KvAllocPlan alloc = kv_allocate(blocks, cfg);
    const KvAllocPlan uniform = kv_allocate_uniform(blocks, cfg);
    const KvAllocPlan random = kv_allocate_random(blocks, cfg);

    CHECK(alloc.status == KvAllocStatus::Ok);
    CHECK(uniform.status == KvAllocStatus::Ok);
    CHECK(random.status == KvAllocStatus::Ok);
    CHECK(alloc.total_bytes <= cfg.total_byte_budget);
    CHECK(uniform.total_bytes <= cfg.total_byte_budget);
    CHECK(random.total_bytes <= cfg.total_byte_budget);
    CHECK(alloc.total_bytes == uniform.total_bytes); // matched at equal bytes

    for (const KvBlockAllocation & a : uniform.allocations) {
        CHECK(a.kind == KvRateKind::BitRate);
        CHECK(a.bits == 4);
    }

    CHECK(alloc.total_weighted_error < uniform.total_weighted_error);

    const KvAllocComparison cmp = kv_compare_allocations(alloc, uniform, random);
    CHECK(cmp.comparable);
    CHECK(cmp.alloc_beats_uniform);
    CHECK(cmp.alloc_vs_uniform_ratio < 1.0);
    CHECK(cmp.bytes_alloc == cmp.bytes_uniform);
}

void test_equal_sensitivity_tie() {
    const std::vector<KvBlock> blocks = homogeneous_blocks(8);
    KvAllocatorConfig cfg = base_cfg(18432); // 36 bits total, 4.5 average

    const KvAllocPlan a = kv_allocate(blocks, cfg);
    const KvAllocPlan b = kv_allocate(blocks, cfg);
    CHECK(a.status == KvAllocStatus::Ok);
    CHECK(a.plan_digest == b.plan_digest);
    CHECK(a.receipt_digest == b.receipt_digest);

    uint8_t lo = 255;
    uint8_t hi = 0;
    for (const KvBlockAllocation & alloc : a.allocations) {
        lo = std::min(lo, alloc.bits);
        hi = std::max(hi, alloc.bits);
    }
    CHECK(hi - lo <= 1);
    CHECK(a.total_bytes <= cfg.total_byte_budget);
}

void test_determinism_and_tamper() {
    const std::vector<KvBlock> blocks = varying_blocks(6);
    const KvAllocatorConfig cfg = base_cfg(12288);

    const KvAllocPlan p1 = kv_allocate(blocks, cfg);
    const KvAllocPlan p2 = kv_allocate(blocks, cfg);
    CHECK(p1.status == KvAllocStatus::Ok);
    CHECK(p1.plan_digest == p2.plan_digest);
    CHECK(p1.receipt_digest == p2.receipt_digest);
    CHECK(kv_alloc_plan_canonical(p1) == kv_alloc_plan_canonical(p2));
    CHECK(kv_verify_alloc_receipt(p1));
    CHECK(kv_alloc_integrity_status(p1) == KvAllocStatus::Ok);

    KvAllocPlan tampered = p1;
    tampered.allocations[0].bytes += 1;
    CHECK(!kv_verify_alloc_receipt(tampered));
    CHECK(kv_alloc_integrity_status(tampered) == KvAllocStatus::NoDataTampered);

    tampered = p1;
    tampered.allocations[1].error *= 2.0;
    CHECK(!kv_verify_alloc_receipt(tampered));

    tampered = p1;
    tampered.plan_digest[0] = tampered.plan_digest[0] == 'a' ? 'b' : 'a';
    CHECK(!kv_verify_alloc_receipt(tampered));
}

void test_controls_deterministic() {
    const std::vector<KvBlock> blocks = homogeneous_blocks(6);
    KvAllocatorConfig cfg = base_cfg(12288);

    const KvAllocPlan u1 = kv_allocate_uniform(blocks, cfg);
    const KvAllocPlan u2 = kv_allocate_uniform(blocks, cfg);
    CHECK(u1.status == KvAllocStatus::Ok);
    CHECK(u1.plan_digest == u2.plan_digest);
    for (const KvBlockAllocation & a : u1.allocations) {
        CHECK(a.kind == KvRateKind::BitRate);
        CHECK(a.bits == u1.allocations[0].bits);
    }

    const KvAllocPlan r1 = kv_allocate_random(blocks, cfg);
    const KvAllocPlan r2 = kv_allocate_random(blocks, cfg);
    CHECK(r1.status == KvAllocStatus::Ok);
    CHECK(r1.plan_digest == r2.plan_digest);
    CHECK(r1.total_bytes <= cfg.total_byte_budget);

    KvAllocatorConfig other = cfg;
    other.seed = cfg.seed ^ 0xDEADBEEFULL;
    const KvAllocPlan r3 = kv_allocate_random(blocks, other);
    CHECK(r3.status == KvAllocStatus::Ok);
    CHECK(r3.total_bytes <= other.total_byte_budget);
}

void test_methods() {
    const std::vector<KvBlock> blocks = varying_blocks(6);
    const KvAllocatorConfig base = base_cfg(12288);
    const KvAllocMethod methods[] = {
        KvAllocMethod::Greedy,
        KvAllocMethod::Lagrangian,
        KvAllocMethod::WaterFilling,
        KvAllocMethod::Knapsack,
    };

    double greedy_error = 0.0;
    double knapsack_error = 0.0;
    for (KvAllocMethod m : methods) {
        KvAllocatorConfig cfg = base;
        cfg.method = m;
        const KvAllocPlan p = kv_allocate(blocks, cfg);
        CHECK_MSG(p.status == KvAllocStatus::Ok,
                  std::string(kv_alloc_method_name(m)) + ": " + reason_of(p));
        if (p.status != KvAllocStatus::Ok) {
            continue;
        }
        CHECK(p.total_bytes <= cfg.total_byte_budget);
        CHECK(kv_verify_alloc_receipt(p));
        CHECK(p.allocations.size() == blocks.size());
        for (size_t i = 0; i < p.allocations.size(); ++i) {
            const KvBlockAllocation & a = p.allocations[i];
            CHECK(a.bytes > 0);
            if (a.kind == KvRateKind::BitRate) {
                CHECK(a.bits >= blocks[i].constraints.min_bits);
                CHECK(a.bits <= blocks[i].constraints.max_bits);
            }
        }
        if (m == KvAllocMethod::Greedy) {
            greedy_error = p.total_weighted_error;
        } else if (m == KvAllocMethod::Knapsack) {
            knapsack_error = p.total_weighted_error;
        }
    }
    // The exact DP can never be worse than the greedy heuristic.
    CHECK(knapsack_error <= greedy_error + 1e-9);
}

void test_rank_and_tensor_families() {
    KvAllocatorConfig cfg = base_cfg(2560);
    cfg.candidate_bits = {8};

    std::vector<KvBlock> blocks;
    KvBlock rank = make_block(0, 1.0, 0.5, 1.0);
    rank.curve = power_curve(100.0, 1.0);
    rank.constraints.allow_rank = true;
    rank.constraints.rank_min = 16;
    rank.constraints.rank_max = 64;
    rank.constraints.rank_step = 16;
    rank.constraints.rank_unit_bytes = 32;
    blocks.push_back(rank);

    KvBlock tensor = make_block(1, 1.0, 0.5, 1.0);
    tensor.curve = power_curve(100.0, 1.0);
    tensor.constraints.allow_tensor = true;
    tensor.constraints.tensor_min = 8;
    tensor.constraints.tensor_max = 32;
    tensor.constraints.tensor_step = 8;
    tensor.constraints.tensor_unit_bytes = 16;
    blocks.push_back(tensor);

    const KvAllocPlan p = kv_allocate(blocks, cfg);
    CHECK(p.status == KvAllocStatus::Ok);
    CHECK(p.allocations.size() == 2);
    CHECK(p.total_bytes <= cfg.total_byte_budget);
    CHECK(p.allocations[0].kind == KvRateKind::Rank);
    CHECK(p.allocations[0].rank >= 16 && p.allocations[0].rank <= 64);
    CHECK(p.allocations[1].kind == KvRateKind::TensorRank);
    CHECK(p.allocations[1].rank >= 8 && p.allocations[1].rank <= 32);
    CHECK(kv_verify_alloc_receipt(p));
}

void test_typed_guards() {
    // Uniform control with disjoint per-block ladders.
    std::vector<KvBlock> blocks = {make_block(0, 1.0, 0.5, 1.0),
                                   make_block(1, 1.0, 0.5, 1.0)};
    blocks[0].constraints.min_bits = 2;
    blocks[0].constraints.max_bits = 7;
    blocks[0].constraints.allowed_bits = {2, 3};
    blocks[1].constraints.min_bits = 2;
    blocks[1].constraints.max_bits = 7;
    blocks[1].constraints.allowed_bits = {6, 7};
    KvAllocatorConfig cfg = base_cfg(1u << 20);
    KvAllocPlan p = kv_allocate_uniform(blocks, cfg);
    CHECK(p.status == KvAllocStatus::NoDataInvalid);
    CHECK(reason_of(p) == "NODATA:uniform-no-common-rate");

    // Knapsack state guard.
    cfg = base_cfg(12288);
    cfg.method = KvAllocMethod::Knapsack;
    cfg.knapsack_max_states = 2;
    p = kv_allocate(varying_blocks(6), cfg);
    CHECK(p.status == KvAllocStatus::NoDataKnapsackSpace);
    CHECK(reason_of(p) == "NODATA:knapsack-space");

    // Non-finite configuration.
    cfg = base_cfg(12288);
    cfg.weights.fisher = std::nan("");
    p = kv_allocate(varying_blocks(2), cfg);
    CHECK(p.status == KvAllocStatus::NoDataNonFinite);
}

void test_execution_class() {
    const std::string cls = kv_alloc_execution_class();
    CHECK(cls.find("quantum") == std::string::npos);
    CHECK(cls.find("classical-cpu") != std::string::npos);
    CHECK(std::string(kv_alloc_status_reason(KvAllocStatus::Ok)) == "OK");
    CHECK(std::string(kv_alloc_status_reason(KvAllocStatus::NoDataTampered)) ==
          "NODATA:tampered-receipt");
}

} // namespace

int main() {
    std::printf("R204 KV sensitivity allocator tests "
                "(SYNTHETIC fixtures only; not a live benchmark)\n");
    test_sha_and_importance();
    test_nodata_inputs();
    test_impossible_budget();
    test_pinned_sensitive_and_constraints();
    test_beats_uniform_and_random();
    test_equal_sensitivity_tie();
    test_determinism_and_tamper();
    test_controls_deterministic();
    test_methods();
    test_rank_and_tensor_families();
    test_typed_guards();
    test_execution_class();
    std::printf("kv_sensitivity_allocator: %d passed, %d failed\n",
                g_tr.passed, g_tr.failed);
    return g_tr.failed == 0 ? 0 : 1;
}
