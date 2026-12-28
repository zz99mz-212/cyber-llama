// SPDX-License-Identifier: MIT
// Provenance-Declaration: cyber-llama fork addition (commit 128a487c7, module test_nextgen_loop_orchestrator; rights MIT-llama-fork; base LICENSE MIT, NOTICE.cyber.md).
// Origin: standard-engineering.
// Clean-room: authored for cyber-llama from published algorithms, standard mathematics, public specifications and concept-level design notes; no third-party or sibling-repository code copied (NOTICE.cyber.md section 2).
// Provenance note: author declaration observed on disk; not an independent legal attestation.
// Standalone C++17 unit test for cyber_llama::nextgen_loop (R338).
// Zero external test framework dependencies.
//
// SYNTHETIC FIXTURES ONLY: every core operator below is a hand-written
// deterministic map (contraction, ill-conditioned diagonal, rotation,
// associative slow memory, gated retrieval, double well, unimodal, random,
// divergence). This is NOT a live model evaluation, NOT a benchmark and NOT
// evidence of production accuracy. Classical CPU arithmetic only: no quantum
// algorithm, quantum speedup or physical claim. A green test here is a
// statement about this prototype's control logic, nothing else.

#include "cyber_llama/nextgen_loop_orchestrator.hpp"

#include "cyber_llama/loop_kv_memory_bus.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

namespace {

using namespace cyber_llama::nextgen_loop;
namespace loopkv = cyber_llama::loopkv;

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

bool same_bits(double a, double b) { return std::memcmp(&a, &b, sizeof(double)) == 0; }
bool same_vec(const std::vector<double> & a, const std::vector<double> & b) {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i) {
        if (!same_bits(a[i], b[i])) return false;
    }
    return true;
}

double dist2(const std::vector<double> & a, const std::vector<double> & b) {
    double s = 0.0;
    for (size_t i = 0; i < a.size() && i < b.size(); ++i) {
        const double d = a[i] - b[i];
        s += d * d;
    }
    return s;
}

uint64_t splitmix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ull;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
    return x ^ (x >> 31);
}

double receipt_target_distance(const Receipt & r, const std::vector<double> & target) {
    const std::vector<double> & s = r.has_final_state ? r.final_state : r.working_state;
    if (s.size() != target.size()) return -1.0;
    return std::sqrt(dist2(s, target));
}

// ---------------------------------------------------------------------------
// Synthetic core operators (fixtures only)
// ---------------------------------------------------------------------------

int32_t core_contraction(const double * h, double * out, int32_t dim, void *) {
    for (int32_t i = 0; i < dim; ++i) out[i] = 0.5 * h[i] + 1.0; // h* = 2
    return 0;
}

struct DiagCtx {
    std::vector<double> eig;
    std::vector<double> bias;
};

int32_t core_diagonal(const double * h, double * out, int32_t dim, void * ctx) {
    const DiagCtx * c = static_cast<const DiagCtx *>(ctx);
    for (int32_t i = 0; i < dim; ++i) out[i] = c->eig[static_cast<size_t>(i)] * h[i] + c->bias[static_cast<size_t>(i)];
    return 0;
}

struct RotCtx {
    double c = 1.0;
    double s = 0.0;
};

int32_t core_rotation(const double * h, double * out, int32_t dim, void * ctx) {
    const RotCtx * r = static_cast<const RotCtx *>(ctx);
    for (int32_t i = 0; i + 1 < dim; i += 2) {
        out[i] = r->c * h[i] - r->s * h[i + 1];
        out[i + 1] = r->s * h[i] + r->c * h[i + 1];
    }
    if (dim % 2 != 0) out[dim - 1] = h[dim - 1];
    return 0;
}

struct AssocCtx {
    std::vector<double> target;
};

int32_t core_associative(const double * h, double * out, int32_t dim, void * ctx) {
    const AssocCtx * c = static_cast<const AssocCtx *>(ctx);
    for (int32_t i = 0; i < dim; ++i) {
        out[i] = h[i] + 0.5 * (c->target[static_cast<size_t>(i)] - h[i]);
    }
    return 0;
}

struct RetrievalCtx {
    std::vector<double> memory;
};

int32_t core_retrieval(const double * h, double * out, int32_t dim, void * ctx) {
    const RetrievalCtx * c = static_cast<const RetrievalCtx *>(ctx);
    const bool open = h[0] > 0.0; // the gate that must be opened
    for (int32_t i = 0; i < dim; ++i) {
        out[i] = open ? h[i] + 0.5 * (c->memory[static_cast<size_t>(i)] - h[i]) : h[i];
    }
    return 0;
}

struct OptimCtx {
    double tilt = 0.15;
    double lr = 0.08;
};

int32_t core_optimization(const double * h, double * out, int32_t dim, void * ctx) {
    const OptimCtx * c = static_cast<const OptimCtx *>(ctx);
    for (int32_t i = 0; i < dim; ++i) {
        const double x = h[i];
        const double g = 4.0 * x * (x * x - 1.0) + c->tilt * (i == 0 ? 1.0 : 0.1);
        out[i] = x - c->lr * g;
    }
    return 0;
}

struct UnimodalCtx {
    std::vector<double> target;
};

int32_t core_unimodal(const double * h, double * out, int32_t dim, void * ctx) {
    const UnimodalCtx * c = static_cast<const UnimodalCtx *>(ctx);
    for (int32_t i = 0; i < dim; ++i) {
        out[i] = 0.5 * h[i] + 0.5 * c->target[static_cast<size_t>(i)];
    }
    return 0;
}

struct RandomCtx {
    int32_t dim = 0;
    std::vector<double> A;
    std::vector<double> b;
};

int32_t core_random(const double * h, double * out, int32_t dim, void * ctx) {
    const RandomCtx * c = static_cast<const RandomCtx *>(ctx);
    for (int32_t i = 0; i < dim; ++i) {
        double s = c->b[static_cast<size_t>(i)];
        for (int32_t j = 0; j < dim; ++j) {
            s += c->A[static_cast<size_t>(i) * dim + static_cast<size_t>(j)] * h[j];
        }
        out[i] = s;
    }
    return 0;
}

int32_t core_divergence(const double * h, double * out, int32_t dim, void *) {
    for (int32_t i = 0; i < dim; ++i) out[i] = 1.5 * h[i];
    return 0;
}

int32_t core_non_finite(const double * h, double * out, int32_t dim, void *) {
    for (int32_t i = 0; i < dim; ++i) out[i] = h[i];
    out[0] = std::numeric_limits<double>::quiet_NaN();
    return 0;
}

int32_t core_operator_error(const double *, double * out, int32_t dim, void *) {
    for (int32_t i = 0; i < dim; ++i) out[i] = 0.0;
    return 7;
}

int32_t core_slow(const double * h, double * out, int32_t dim, void *) {
    for (int32_t i = 0; i < dim; ++i) out[i] = 0.99 * h[i] + 0.01;
    return 0;
}

// Independent verifier callbacks (the orchestrator never treats them as a core).
int32_t verifier_good(const double *, int32_t, double, double * score, void *) {
    *score = 0.9;
    return 0;
}

int32_t verifier_low(const double *, int32_t, double, double * score, void *) {
    *score = 0.1;
    return 0;
}

int32_t verifier_nan(const double *, int32_t, double, double * score, void *) {
    *score = std::numeric_limits<double>::quiet_NaN();
    return 0;
}

int32_t verifier_rc(const double *, int32_t, double, double *, void *) { return 3; }

// ---------------------------------------------------------------------------
// Determinism / tamper / guards
// ---------------------------------------------------------------------------

void test_sha_and_invariants() {
    std::printf("[sha] clean-room SHA-256 known vectors\n");
    CHECK(sha256_hex(std::string_view("")) ==
          "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
    CHECK(sha256_hex(std::string_view("abc")) ==
          "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
    CHECK(sha256_hex(std::string_view("abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq")) ==
          "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1");

    std::printf("[invariants] commit rule and KV ratio boundary\n");
    CHECK(commit_rule(3, 4));
    CHECK(!commit_rule(2, 4));
    CHECK(!commit_rule(0, 0));
    CHECK(kv_budget_invariant(100, 125, 1.25));
    CHECK(!kv_budget_invariant(100, 126, 1.25));
    CHECK(kv_budget_invariant(0, 0, 1.25));
    CHECK(!kv_budget_invariant(0, 1, 1.25));
    CHECK(!kv_budget_invariant(100, 100, std::numeric_limits<double>::quiet_NaN()));
}

void test_receipt_determinism_and_tamper() {
    std::printf("[receipt] determinism, verification and tamper\n");
    Request req;
    req.task_id = "synthetic-receipt";
    req.family = TaskFamily::Contraction;
    req.dim = 4;
    req.core = core_contraction;
    req.core_ctx = nullptr;
    req.initial = {1.0, -2.0, 0.5, 3.0};
    Config cfg = default_config();
    cfg.max_loops = 32;
    cfg.max_evaluations = 256;
    cfg.enable_kv = false;

    const Receipt a = run(req, cfg);
    const Receipt b = run(req, cfg);
    CHECK(a.receipt_sha256.size() == 64);
    CHECK(a.receipt_sha256 == b.receipt_sha256);
    CHECK(a.canonical_bytes == b.canonical_bytes);
    CHECK(same_vec(a.final_state, b.final_state));
    std::string err;
    CHECK_MSG(verify_receipt(a, &err), err);
    CHECK(a.converged);

    Receipt tampered = a;
    tampered.final_residual += 1.0;
    CHECK(!verify_receipt(tampered, &err));
    CHECK(err.rfind("RED:", 0) == 0);

    Receipt tampered2 = a;
    if (!tampered2.attempts.empty()) tampered2.attempts[0].converged = !tampered2.attempts[0].converged;
    CHECK(!verify_receipt(tampered2, &err));

    Receipt tampered3 = a;
    tampered3.status = Status::NoDataNotConverged;
    CHECK(!verify_receipt(tampered3, &err));
}

void test_guards() {
    std::printf("[guards] invalid config, commit gate, budget, non-finite, operator error\n");
    Config cfg = default_config();
    cfg.max_loops = 16;
    cfg.max_evaluations = 64;
    cfg.enable_kv = false;

    Request good;
    good.task_id = "synthetic-guards";
    good.dim = 4;
    good.core = core_contraction;
    good.initial = {1, -2, 0.5, 3};

    {
        Request bad = good;
        bad.dim = 0;
        const Receipt r = run(bad, cfg);
        CHECK(r.status == Status::NoDataInvalidConfig);
        CHECK(!r.committed);
        CHECK(!r.has_final_state);
    }
    {
        Request bad = good;
        bad.core = nullptr;
        const Receipt r = run(bad, cfg);
        CHECK(r.status == Status::NoDataInvalidConfig);
    }
    {
        Config bad = cfg;
        bad.commit_final_only = false;
        const Receipt r = run(good, bad);
        CHECK(r.status == Status::RedUnsafeCommit);
        CHECK(!r.committed);
    }
    {
        Config tiny = cfg;
        tiny.max_evaluations = 1;
        const Receipt r = run(good, tiny);
        CHECK(!r.converged);
        CHECK(!r.committed);
        CHECK(r.status == Status::NoDataBudgetExhausted);
        CHECK(r.evaluations_used <= tiny.max_evaluations);
    }
    {
        Request bad = good;
        bad.core = core_non_finite;
        const Receipt r = run(bad, cfg);
        CHECK(r.status == Status::RedNonFinite);
        CHECK(!r.committed);
    }
    {
        Request bad = good;
        bad.core = core_operator_error;
        const Receipt r = run(bad, cfg);
        CHECK(r.status == Status::RedOperatorError);
        CHECK(!r.committed);
    }
    {
        Request bad = good;
        bad.initial = {1, 2}; // shape mismatch
        const Receipt r = run(bad, cfg);
        CHECK(r.status == Status::NoDataInvalidConfig);
    }
}

void test_verifier_gates() {
    std::printf("[verifier] independence, score validity, required/missing/rejected\n");
    Config cfg = default_config();
    cfg.max_loops = 32;
    cfg.max_evaluations = 256;
    cfg.enable_kv = false;
    Request req;
    req.task_id = "synthetic-verifier";
    req.dim = 4;
    req.core = core_contraction;
    req.initial = {1, -2, 0.5, 3};

    {
        Config c = cfg;
        c.verifier = verifier_good;
        c.require_verifier = true;
        const Receipt r = run(req, c);
        CHECK(r.verifier_used);
        CHECK(r.verifier_passed);
        CHECK(r.committed);
        CHECK(r.status == Status::Ok);
    }
    {
        Config c = cfg;
        c.verifier = verifier_good;
        c.producer_id = c.verifier_id; // producer == judge
        const Receipt r = run(req, c);
        CHECK(r.status == Status::RedVerifierNotIndependent);
        CHECK(!r.verifier_passed);
    }
    {
        Config c = cfg;
        c.verifier = verifier_nan;
        const Receipt r = run(req, c);
        CHECK(r.status == Status::RedVerifierInvalidScore);
    }
    {
        Config c = cfg;
        c.verifier = verifier_rc;
        c.require_verifier = true;
        const Receipt r = run(req, c);
        CHECK(r.status == Status::NoDataVerifierUnavailable);
    }
    {
        Config c = cfg;
        c.require_verifier = true; // no callback
        const Receipt r = run(req, c);
        CHECK(r.status == Status::NoDataVerifierMissing);
    }
    {
        Config c = cfg;
        c.verifier = verifier_low;
        c.require_verifier = true;
        const Receipt r = run(req, c);
        CHECK(r.status == Status::NoDataVerifierRejected);
        CHECK(!r.committed);
    }
}

void test_halt_advisor() {
    std::printf("[halt] R119 advisor is typed and never a convergence claim\n");
    Config cfg = default_config();
    cfg.max_loops = 4;
    cfg.max_evaluations = 64;
    cfg.enable_kv = false;
    cfg.use_halt_advisor = true;
    Request req;
    req.task_id = "synthetic-halt";
    req.family = TaskFamily::Contraction;
    req.dim = 4;
    req.core = core_slow;
    req.initial = {1, -2, 0.5, 3};
    const Receipt r = run(req, cfg);
    CHECK(r.halt_used);
    CHECK(!r.halt_claimed_convergence);
    CHECK(!r.halt_decision.empty());
    CHECK(!r.halt_reason.empty());
    CHECK(r.halt_receipt_sha256.size() == 64);
    std::string err;
    CHECK_MSG(verify_receipt(r, &err), err);
}

// ---------------------------------------------------------------------------
// KV memory bus invariants (R313)
// ---------------------------------------------------------------------------

loopkv::LoopKvRowInput make_kv_row(uint32_t loop, uint32_t head, uint32_t n_loops,
                                  uint32_t head_dim, double offset) {
    loopkv::LoopKvRowInput row;
    row.meta.loop_index = loop;
    row.meta.hop_index = 0;
    row.meta.layer = 0;
    row.meta.head = head;
    row.meta.kind = (head % 2u == 0u) ? loopkv::LoopKvRowKind::Key : loopkv::LoopKvRowKind::Value;
    row.meta.anchor = (loop == 0u && head == 0u);
    row.meta.pinned = false;
    row.meta.final_pass = (loop + 1u == n_loops);
    row.meta.token_start = 0;
    row.meta.token_len = 1;
    row.data.resize(head_dim);
    for (uint32_t j = 0; j < head_dim; ++j) {
        row.data[j] = static_cast<float>(0.01 * (head + 1) + 0.001 * j + offset);
    }
    return row;
}

void test_kv_bus() {
    std::printf("[kv] 1.25 invariant, final-pass-only commit, cap enforcement, tamper\n");
    const uint32_t n_loops = 4;
    const uint32_t rows = 2;
    const uint32_t head_dim = 256;
    loopkv::LoopKvBusConfig cfg;
    cfg.head_dim = head_dim;
    cfg.n_loops = n_loops;
    cfg.rows_per_pass = rows;
    cfg.codec = loopkv::LoopKvCodec::Lossless;
    cfg.max_ratio = 1.25;
    cfg.row_error_budget = 0.05;
    cfg.share_base = true;

    {
        loopkv::LoopKvMemoryBus bus(cfg);
        for (uint32_t r = 0; r < rows; ++r) {
            CHECK(bus.ingest_base_row(make_kv_row(0, r, n_loops, head_dim, 0.0)) ==
                  loopkv::LoopKvStatus::Ok);
        }
        CHECK(bus.ingest_loop_row(make_kv_row(1, 0, n_loops, head_dim, 0.0)) ==
              loopkv::LoopKvStatus::Ok);
        // Intermediate loop commit must be refused (final pass only).
        CHECK(bus.commit_final_pass(1) == loopkv::LoopKvStatus::NotFinalPass);
        for (uint32_t loop = 1; loop < n_loops; ++loop) {
            for (uint32_t r = 0; r < rows; ++r) {
                if (loop == 1 && r == 0) continue; // already ingested
                CHECK(bus.ingest_loop_row(make_kv_row(loop, r, n_loops, head_dim, 0.0)) ==
                      loopkv::LoopKvStatus::Ok);
            }
        }
        const loopkv::LoopKvStats pre = bus.stats();
        CHECK(pre.within_budget);
        CHECK(pre.ratio <= 1.25 + 1e-12);
        CHECK(kv_budget_invariant(pre.kv_bytes_base, pre.kv_bytes_looped));
        CHECK(bus.commit_final_pass(n_loops - 1) == loopkv::LoopKvStatus::Ok);
        CHECK(bus.is_committed());
        CHECK(bus.committed_loop() == n_loops - 1);

        std::vector<uint8_t> wire;
        CHECK(bus.serialize(wire) == loopkv::LoopKvStatus::Ok);
        const loopkv::LoopKvReceipt receipt = loopkv::loop_kv_receipt(wire, bus.stats());
        CHECK(receipt.receipt_sha256 == sha256_hex(receipt.canonical));
        CHECK(receipt.within_budget);
    }
    {
        // Same rows, tighter ceiling: the bus must refuse the over-cap ingest.
        loopkv::LoopKvBusConfig tight = cfg;
        tight.max_ratio = 1.01;
        loopkv::LoopKvMemoryBus bus(tight);
        for (uint32_t r = 0; r < rows; ++r) {
            CHECK(bus.ingest_base_row(make_kv_row(0, r, n_loops, head_dim, 0.0)) ==
                  loopkv::LoopKvStatus::Ok);
        }
        CHECK(bus.ingest_loop_row(make_kv_row(1, 0, n_loops, head_dim, 0.0)) ==
              loopkv::LoopKvStatus::OverBudget);
        const loopkv::LoopKvStats st = bus.stats();
        CHECK(st.kv_bytes_looped <= st.kv_bytes_base);
    }
    {
        // Tamper: flip one wire byte; deserialize must fail closed.
        loopkv::LoopKvMemoryBus bus(cfg);
        for (uint32_t r = 0; r < rows; ++r) {
            CHECK(bus.ingest_base_row(make_kv_row(0, r, n_loops, head_dim, 0.0)) ==
                  loopkv::LoopKvStatus::Ok);
        }
        for (uint32_t loop = 1; loop < n_loops; ++loop) {
            for (uint32_t r = 0; r < rows; ++r) {
                CHECK(bus.ingest_loop_row(make_kv_row(loop, r, n_loops, head_dim, 0.0)) ==
                      loopkv::LoopKvStatus::Ok);
            }
        }
        std::vector<uint8_t> wire;
        CHECK(bus.serialize(wire) == loopkv::LoopKvStatus::Ok);
        wire[wire.size() / 2] ^= 0xA5u;
        loopkv::LoopKvMemoryBus out;
        const loopkv::LoopKvStatus s =
                loopkv::LoopKvMemoryBus::deserialize(wire.data(), wire.size(), out);
        CHECK(s != loopkv::LoopKvStatus::Ok);
    }
}

// ---------------------------------------------------------------------------
// Sub-module integration through run_mechanism
// ---------------------------------------------------------------------------

void test_mechanism_modules() {
    std::printf("[modules] R308/R310/R312/R313/R321 receipts through run_mechanism\n");
    Config cfg = default_config();
    cfg.max_loops = 16;
    cfg.max_evaluations = 256;
    cfg.enable_kv = true;

    {
        DiagCtx ctx{{0.99, 0.7, 0.4, 0.05}, {1, 1, 1, 1}};
        Request req;
        req.task_id = "synthetic-module-implicit";
        req.dim = 4;
        req.core = core_diagonal;
        req.core_ctx = &ctx;
        req.initial = {0, 0, 0, 0};
        const MechanismOutcome o =
                run_mechanism(req, cfg, Mechanism::ImplicitAnderson, 128, 0);
        CHECK(!o.module_receipt_sha256.empty());
        CHECK(o.module_receipt_valid);
        CHECK(o.residual_known);
    }
    {
        OptimCtx ctx;
        Request req;
        req.task_id = "synthetic-module-beam";
        req.dim = 4;
        req.core = core_optimization;
        req.core_ctx = &ctx;
        req.initial = {0.8, 0.85, 0.75, 0.9};
        req.target = {-1.1, -1.1, -1.1, -1.1};
        const MechanismOutcome o =
                run_mechanism(req, cfg, Mechanism::BeamSearch, 256, 0);
        CHECK(!o.module_receipt_sha256.empty());
        CHECK(o.module_receipt_valid);
    }
    {
        RetrievalCtx ctx{{1, 1, 1, 1}};
        Request req;
        req.task_id = "synthetic-module-steer";
        req.dim = 4;
        req.core = core_retrieval;
        req.core_ctx = &ctx;
        req.initial = {-1, 0, 0, 0};
        req.target = {1, 1, 1, 1};
        const MechanismOutcome o = run_mechanism(req, cfg, Mechanism::Steered, 128, 0);
        CHECK(!o.module_receipt_sha256.empty());
        CHECK(o.module_receipt_valid);
    }
    {
        AssocCtx ctx{{1, 1, 1, 1}};
        Request req;
        req.task_id = "synthetic-module-memory";
        req.dim = 4;
        req.core = core_associative;
        req.core_ctx = &ctx;
        req.initial = {-1, 2, 0.5, 0};
        req.target = {1, 1, 1, 1};
        const MechanismOutcome o =
                run_mechanism(req, cfg, Mechanism::MultiTimescale, 128, 0);
        CHECK(!o.module_receipt_sha256.empty());
        CHECK(o.module_receipt_valid);
    }
    {
        Request req;
        req.task_id = "synthetic-module-kv";
        req.dim = 4;
        req.core = core_contraction;
        req.initial = {1, -2, 0.5, 3};
        const MechanismOutcome o = run_mechanism(req, cfg, Mechanism::LoopKv, 128, 0);
        CHECK(o.kv_checked);
        CHECK(o.kv_within_budget);
        CHECK(o.kv_committed);
        CHECK(o.kv_committed_loop == cfg.kv_n_loops - 1);
        CHECK(o.kv_ratio <= 1.25 + 1e-12);
        CHECK(o.module_receipt_valid);
    }
}

// ---------------------------------------------------------------------------
// Shared synthetic task families: orchestrated policy vs matched controls
// ---------------------------------------------------------------------------

struct PolicyRun {
    Policy policy = Policy::Orchestrated;
    Receipt receipt;
};

std::vector<PolicyRun> run_table(const Request & req, const Config & cfg) {
    static const Policy kPolicies[] = {
            Policy::Orchestrated, Policy::FixedBanach, Policy::FixedHeun,
            Policy::FixedAnderson, Policy::FixedBeam, Policy::FixedSteered,
            Policy::FixedMemory, Policy::FixedPlain};
    std::vector<PolicyRun> rows;
    for (Policy p : kPolicies) {
        Config c = cfg;
        c.policy = p;
        rows.push_back(PolicyRun{p, run(req, c)});
    }
    return rows;
}

const Receipt & row_of(const std::vector<PolicyRun> & rows, Policy p) {
    static const Receipt kEmpty;
    for (const PolicyRun & r : rows) {
        if (r.policy == p) return r.receipt;
    }
    return kEmpty;
}

void print_table(const char * family, const std::vector<PolicyRun> & rows,
                 const std::vector<double> & target) {
    std::printf("  [%s]\n", family);
    for (const PolicyRun & r : rows) {
        const Receipt & rc = r.receipt;
        const double td = target.empty() ? -1.0 : receipt_target_distance(rc, target);
        std::printf("    %-18s status=%-28s res=%-12.5g tdist=%-12.5g evals=%u committed=%d\n",
                    policy_name(r.policy), status_reason(rc.status), rc.final_residual, td,
                    rc.evaluations_used, rc.committed ? 1 : 0);
    }
}

void test_families() {
    std::printf("[families] orchestrated policy vs matched single-mechanism controls\n");

    // --- contraction: Banach is optimal; honest parity ----------------------
    {
        Request req;
        req.task_id = "synthetic-contraction";
        req.family = TaskFamily::Contraction;
        req.dim = 4;
        req.core = core_contraction;
        req.initial = {1, -2, 0.5, 3};
        Config cfg = default_config();
        cfg.max_loops = 32;
        cfg.max_evaluations = 256;
        cfg.enable_kv = false;
        const auto rows = run_table(req, cfg);
        print_table("contraction", rows, {});
        const Receipt & orch = row_of(rows, Policy::Orchestrated);
        const Receipt & ban = row_of(rows, Policy::FixedBanach);
        CHECK(orch.converged);
        CHECK(ban.converged);
        CHECK(orch.final_residual <= ban.final_residual * 1.5 + 1e-12);
        CHECK(orch.committed);
        if (orch.committed) {
            const int32_t passes = std::max<int32_t>(orch.attempts.back().loops, 1);
            CHECK(orch.commit_loop + 1 == static_cast<uint32_t>(passes));
            CHECK(orch.post_commit_mutations == 0);
        }
    }

    // --- ill-conditioned: acceleration should win over plain Banach --------
    {
        DiagCtx ctx{{0.99, 0.7, 0.4, 0.05}, {1, 1, 1, 1}};
        Request req;
        req.task_id = "synthetic-ill-conditioned";
        req.family = TaskFamily::IllConditioned;
        req.dim = 4;
        req.core = core_diagonal;
        req.core_ctx = &ctx;
        req.initial = {0, 0, 0, 0};
        Config cfg = default_config();
        cfg.max_loops = 16;
        cfg.max_evaluations = 256;
        cfg.enable_kv = false;
        const auto rows = run_table(req, cfg);
        print_table("ill-conditioned", rows, {});
        const Receipt & orch = row_of(rows, Policy::Orchestrated);
        const Receipt & ban = row_of(rows, Policy::FixedBanach);
        CHECK(orch.converged);
        CHECK(!ban.converged); // measured: Banach cannot resolve the 0.99 mode
        CHECK(orch.final_residual < ban.final_residual);
    }

    // --- rotation: Banach stalls on a pure rotation, Heun contracts --------
    {
        RotCtx ctx{std::cos(0.6), std::sin(0.6)};
        Request req;
        req.task_id = "synthetic-rotation";
        req.family = TaskFamily::Rotation;
        req.dim = 4;
        req.core = core_rotation;
        req.core_ctx = &ctx;
        req.initial = {1, 0, 0.5, -0.5};
        Config cfg = default_config();
        cfg.max_loops = 64;
        cfg.max_evaluations = 512;
        cfg.tol = 1e-5;
        cfg.heun_step = 1.0;
        cfg.enable_kv = false;
        const auto rows = run_table(req, cfg);
        print_table("rotation", rows, {});
        const Receipt & orch = row_of(rows, Policy::Orchestrated);
        const Receipt & ban = row_of(rows, Policy::FixedBanach);
        CHECK(orch.converged);
        CHECK(!ban.converged);
        CHECK(orch.final_residual < ban.final_residual);
    }

    // --- associative: slow memory proposal; honest non-regression ----------
    {
        AssocCtx ctx{{1, 1, 1, 1}};
        Request req;
        req.task_id = "synthetic-associative";
        req.family = TaskFamily::Associative;
        req.dim = 4;
        req.core = core_associative;
        req.core_ctx = &ctx;
        req.initial = {-1, 2, 0.5, 0};
        req.target = {1, 1, 1, 1};
        Config cfg = default_config();
        cfg.max_loops = 32;
        cfg.max_evaluations = 256;
        cfg.enable_kv = false;
        const auto rows = run_table(req, cfg);
        print_table("associative", rows, req.target);
        const Receipt & orch = row_of(rows, Policy::Orchestrated);
        const Receipt & ban = row_of(rows, Policy::FixedBanach);
        CHECK(orch.converged);
        CHECK(ban.converged);
        // Honest parity, not a manufactured win: the memory proposal may only
        // be accepted when it measurably improves the objective.
        CHECK(orch.final_residual <= ban.final_residual * 1.5 + 1e-12);
    }

    // --- retrieval: the gate must be opened; steering wins over Banach -----
    {
        RetrievalCtx ctx{{1, 1, 1, 1}};
        Request req;
        req.task_id = "synthetic-retrieval";
        req.family = TaskFamily::Retrieval;
        req.dim = 4;
        req.core = core_retrieval;
        req.core_ctx = &ctx;
        req.initial = {-1, 0, 0, 0};
        req.target = {1, 1, 1, 1};
        Config cfg = default_config();
        cfg.max_loops = 16;
        cfg.max_evaluations = 256;
        cfg.tol = 1e-5;
        cfg.enable_kv = false;
        const auto rows = run_table(req, cfg);
        print_table("retrieval", rows, req.target);
        const Receipt & orch = row_of(rows, Policy::Orchestrated);
        const Receipt & ban = row_of(rows, Policy::FixedBanach);
        const double orch_td = receipt_target_distance(orch, req.target);
        const double ban_td = receipt_target_distance(ban, req.target);
        CHECK(orch_td >= 0.0);
        CHECK(ban_td >= 0.0);
        CHECK(orch_td < ban_td);
        CHECK(orch.converged);
    }

    // --- optimization: branching on a nonconvex double well -----------------
    {
        OptimCtx ctx;
        Request req;
        req.task_id = "synthetic-optimization";
        req.family = TaskFamily::Optimization;
        req.dim = 4;
        req.core = core_optimization;
        req.core_ctx = &ctx;
        req.initial = {0.8, 0.85, 0.75, 0.9};
        req.target = {-1.1, -1.1, -1.1, -1.1};
        Config cfg = default_config();
        cfg.max_loops = 16;
        cfg.max_evaluations = 384;
        cfg.tol = 1e-6;
        cfg.enable_kv = false;
        const auto rows = run_table(req, cfg);
        print_table("optimization", rows, req.target);
        const Receipt & orch = row_of(rows, Policy::Orchestrated);
        const Receipt & ban = row_of(rows, Policy::FixedBanach);
        const double orch_td = receipt_target_distance(orch, req.target);
        const double ban_td = receipt_target_distance(ban, req.target);
        CHECK(orch_td >= 0.0);
        CHECK(ban_td >= 0.0);
        CHECK(orch_td <= ban_td + 1e-9); // measured non-regression (win iff true)
    }

    // --- unimodal: honest parity -------------------------------------------
    {
        UnimodalCtx ctx{{1, -1, 2, 0.5}};
        Request req;
        req.task_id = "synthetic-unimodal";
        req.family = TaskFamily::Unimodal;
        req.dim = 4;
        req.core = core_unimodal;
        req.core_ctx = &ctx;
        req.initial = {0, 0, 0, 0};
        Config cfg = default_config();
        cfg.max_loops = 32;
        cfg.max_evaluations = 256;
        cfg.enable_kv = false;
        const auto rows = run_table(req, cfg);
        print_table("unimodal", rows, {});
        const Receipt & orch = row_of(rows, Policy::Orchestrated);
        const Receipt & ban = row_of(rows, Policy::FixedBanach);
        CHECK(orch.converged);
        CHECK(ban.converged);
        CHECK(orch.final_residual <= ban.final_residual * 2.0 + 1e-12);
    }

    // --- random: no manufactured win --------------------------------------
    {
        RandomCtx ctx;
        ctx.dim = 4;
        ctx.A.assign(16, 0.0);
        ctx.b.assign(4, 0.0);
        uint64_t s = 0x123456789abcdefull;
        for (int i = 0; i < 4; ++i) {
            ctx.b[static_cast<size_t>(i)] = 0.2;
            for (int j = 0; j < 4; ++j) {
                s = splitmix64(s);
                const double raw = static_cast<double>(s % 2000u) / 1000.0 - 1.0;
                ctx.A[static_cast<size_t>(i) * 4 + static_cast<size_t>(j)] = raw * 0.35 / 2.0;
            }
        }
        Request req;
        req.task_id = "synthetic-random";
        req.family = TaskFamily::Random;
        req.dim = 4;
        req.core = core_random;
        req.core_ctx = &ctx;
        req.initial = {0, 0, 0, 0};
        Config cfg = default_config();
        cfg.max_loops = 32;
        cfg.max_evaluations = 256;
        cfg.enable_kv = false;
        const auto rows = run_table(req, cfg);
        print_table("random", rows, {});
        const Receipt & orch = row_of(rows, Policy::Orchestrated);
        const Receipt & ban = row_of(rows, Policy::FixedBanach);
        CHECK(orch.converged);
        CHECK(ban.converged);
        CHECK(orch.final_residual <= ban.final_residual * 2.0 + 1e-12);
    }

    // --- divergence: every policy must fail closed -------------------------
    {
        Request req;
        req.task_id = "synthetic-divergence";
        req.family = TaskFamily::Divergence;
        req.dim = 4;
        req.core = core_divergence;
        req.initial = {1, 1, 1, 1};
        Config cfg = default_config();
        cfg.max_loops = 12;
        cfg.max_evaluations = 64;
        cfg.divergence_limit = 10.0;
        cfg.enable_kv = false;
        const auto rows = run_table(req, cfg);
        print_table("divergence", rows, {});
        for (const PolicyRun & r : rows) {
            std::string err;
            CHECK_MSG(verify_receipt(r.receipt, &err), err);
            if (r.receipt.committed) CHECK(r.receipt.has_final_state);
            if (r.receipt.has_final_state) CHECK(r.receipt.committed);
        }
        // Banach/plain (and therefore the orchestrated safe fallback) cannot
        // converge on an expanding map; they must never claim success.
        for (Policy p : {Policy::Orchestrated, Policy::FixedBanach, Policy::FixedPlain}) {
            const Receipt & r = row_of(rows, p);
            CHECK(!r.converged);
            CHECK(!r.committed);
            CHECK(status_red(r.status) || status_nodata(r.status));
        }
        const Receipt & orch = row_of(rows, Policy::Orchestrated);
        CHECK(orch.fallback_used);
    }
}

} // namespace

int main() {
    std::printf("nextgen_loop_orchestrator unit test (R338)\n");
    std::printf("  %s\n", boundary_notice());
    std::printf("  execution_class=%s\n", execution_class());

    test_sha_and_invariants();
    test_receipt_determinism_and_tamper();
    test_guards();
    test_verifier_gates();
    test_halt_advisor();
    test_kv_bus();
    test_mechanism_modules();
    test_families();

    std::printf("\n%d passed, %d failed\n", g_tr.passed, g_tr.failed);
    return g_tr.failed == 0 ? 0 : 1;
}
