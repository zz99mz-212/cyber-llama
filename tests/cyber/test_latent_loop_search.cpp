// Clean-room standalone C++17 tests for cyber_llama::latent_loop_search.
// All fixtures in this file are SYNTHETIC and run on classical CPU only.
// No external framework; links only the C++ standard library.

#include "cyber_llama/latent_loop_search.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <string>
#include <vector>

namespace {

using namespace cyber_llama::latent_loop_search;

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
#define CHECK_EQ(a, b) \
    g_tr.check((a) == (b), #a " == " #b, __FILE__, __LINE__)

bool starts_with(const std::string & s, const std::string & prefix) {
    return s.size() >= prefix.size() &&
           s.compare(0u, prefix.size(), prefix) == 0u;
}

bool near(double a, double b, double eps = 1.0e-9) {
    return std::fabs(a - b) <= eps;
}

Config base_config() {
    Config c;
    c.beam_width = 6u;
    c.perturb_per_parent = 2u;
    c.recombination_top_k = 3u;
    c.max_evaluations = 2000u;
    c.fixed_depth = 6u;
    return c;
}

void check_verified(const Environment & env, const Config & cfg,
                    const Receipt & r, const std::string & label = "") {
    std::string err;
    const bool ok = verify_receipt(r, env, cfg, &err);
    CHECK_MSG(ok, label + " verify error: " + err);
    CHECK_EQ(err, std::string(""));
}

void test_scope_tokens_sha_and_determinism() {
    CHECK_EQ(sha256_hex("abc"),
             std::string("ba7816bf8f01cfea414140de5dae2223b00361a396177a9c"
                         "b410ff61f20015ad"));
    CHECK(is_sha256_hex(sha256_hex("")));
    CHECK(!is_sha256_hex("abc"));
    CHECK(!is_sha256_hex(std::string(64u, 'A')));
    CHECK_EQ(std::string(execution_class()),
             std::string("classical-cpu-deterministic"));
    const std::string note(scope_note());
    CHECK(note.find("SYNTHETIC") != std::string::npos);
    CHECK(note.find("classical CPU") != std::string::npos);
    CHECK(note.find("no quantum") != std::string::npos);
    CHECK(note.find("no consciousness") != std::string::npos);

    CHECK_EQ(std::string(method_name(Method::BeamRecombine)),
             std::string("beam_recombine"));
    CHECK_EQ(std::string(method_name(Method::BanachSingle)),
             std::string("banach_single"));
    CHECK_EQ(std::string(method_name(Method::HeunSingle)),
             std::string("heun_single"));
    CHECK_EQ(std::string(method_name(Method::GreedyBeam)),
             std::string("greedy_beam"));
    CHECK_EQ(std::string(method_name(Method::FixedDepth)),
             std::string("fixed_depth"));

    CHECK_EQ(std::string(synthetic_task_name(SyntheticTask::MultiBranch)),
             std::string("multi_branch"));
    CHECK_EQ(std::string(synthetic_task_name(SyntheticTask::Associative)),
             std::string("associative"));
    CHECK_EQ(std::string(synthetic_task_name(SyntheticTask::Retrieval)),
             std::string("retrieval"));
    CHECK_EQ(std::string(synthetic_task_name(SyntheticTask::Optimization)),
             std::string("optimization"));
    CHECK_EQ(std::string(synthetic_task_name(SyntheticTask::Unimodal)),
             std::string("unimodal"));
    CHECK_EQ(std::string(synthetic_task_name(SyntheticTask::RandomTrap)),
             std::string("random_trap"));

    CHECK_EQ(std::string(status_token(Status::Ok)), std::string("OK"));
    CHECK_EQ(std::string(status_token(Status::NoDataMissingVerifier)),
             std::string("NODATA:missing-verifier"));
    CHECK_EQ(std::string(status_token(Status::RedDiverged)),
             std::string("RED:diverged"));
    CHECK(status_is_ok(Status::Ok));
    CHECK(status_is_nodata(Status::NoDataBudgetExhausted));
    CHECK(status_is_red(Status::RedNonFinite));
    CHECK(logical_evaluation_bytes(8u) > 0u);
    CHECK(logical_verifier_bytes(8u) > 0u);

    Environment env = make_synthetic_environment(SyntheticTask::Unimodal, 0u, 8u);
    Config cfg = base_config();
    cfg.max_loops = 12u;
    std::string reason;
    CHECK(validate_config(cfg, &reason));
    CHECK(validate_environment(env, &reason));
    CHECK(near(env.success_energy, 1.0e-3));

    Receipt a = run(env, cfg);
    Receipt b = run(env, cfg);
    CHECK(status_is_ok(a.status));
    CHECK_EQ(a.receipt_sha256, b.receipt_sha256);
    CHECK_EQ(a.signature, b.signature);
    CHECK_EQ(a.result_sha256, b.result_sha256);
    CHECK_EQ(canonical_receipt_json(a), canonical_receipt_json(b));
    CHECK(is_sha256_hex(a.receipt_sha256));
    CHECK(is_sha256_hex(a.signature));
    CHECK_EQ(a.signature_scheme,
             std::string("deterministic-sha256-domain-separated-integrity-v1"));
    CHECK_EQ(a.method, Method::BeamRecombine);
    CHECK_EQ(a.task_kind, std::string("unimodal"));
    CHECK(a.synthetic);
    CHECK(a.has_final_state);
    check_verified(env, cfg, a, "determinism");

    Config cfg2 = cfg;
    cfg2.seed = 7u;
    Receipt c = run(env, cfg2);
    CHECK(c.receipt_sha256 != a.receipt_sha256);
    check_verified(env, cfg2, c, "seed-diff");
}

void test_tamper_and_receipt_binding() {
    Environment env = make_synthetic_environment(SyntheticTask::MultiBranch, 0u, 8u);
    Config cfg = base_config();
    cfg.max_loops = 12u;
    Receipt r = run(env, cfg);
    CHECK(status_is_ok(r.status));
    CHECK(r.solved);
    CHECK(r.has_final_state);
    check_verified(env, cfg, r, "base");

    std::string err;
    Receipt bad = r;
    bad.final_energy += 0.25;
    CHECK(!verify_receipt(bad, &err));
    CHECK(starts_with(err, "RED:tampered:"));

    bad = r;
    bad.final_state[0] += 0.5;
    err.clear();
    CHECK(!verify_receipt(bad, &err));
    CHECK(starts_with(err, "RED:tampered:"));

    bad = r;
    bad.solved = false;
    err.clear();
    CHECK(!verify_receipt(bad, &err));
    CHECK(starts_with(err, "RED:tampered:"));

    bad = r;
    bad.receipt_sha256[0] = (bad.receipt_sha256[0] == 'a') ? 'b' : 'a';
    err.clear();
    CHECK(!verify_receipt(bad, &err));
    CHECK(starts_with(err, "RED:tampered:"));

    bad = r;
    bad.signature[0] = (bad.signature[0] == 'a') ? 'b' : 'a';
    err.clear();
    CHECK(!verify_receipt(bad, &err));
    CHECK(starts_with(err, "RED:tampered:"));

    bad = r;
    bad.signature_scheme = "none";
    err.clear();
    CHECK(!verify_receipt(bad, &err));
    CHECK(starts_with(err, "RED:tampered:"));

    bad = r;
    bad.status = Status::NoDataBudgetExhausted;
    err.clear();
    CHECK(!verify_receipt(bad, &err));
    CHECK(starts_with(err, "RED:tampered:"));

    bad = r;
    bad.method_name = "banach_single";
    err.clear();
    CHECK(!verify_receipt(bad, &err));
    CHECK(starts_with(err, "RED:tampered:"));

    bad = r;
    if (!bad.final_beam.empty()) bad.final_beam[0].energy += 99.0;
    err.clear();
    CHECK(!verify_receipt(bad, &err));
    CHECK(starts_with(err, "RED:tampered:"));

    bad = r;
    bad.result_sha256[0] = (bad.result_sha256[0] == 'a') ? 'b' : 'a';
    err.clear();
    CHECK(!verify_receipt(bad, &err));
    CHECK(starts_with(err, "RED:tampered:"));

    bad = r;
    bad.input_sha256[0] = (bad.input_sha256[0] == 'a') ? 'b' : 'a';
    err.clear();
    CHECK(!verify_receipt(bad, &err));
    CHECK(starts_with(err, "RED:tampered:"));

    bad = r;
    bad.environment_sha256[0] =
            (bad.environment_sha256[0] == 'a') ? 'b' : 'a';
    err.clear();
    CHECK(!verify_receipt(bad, &err));
    CHECK(starts_with(err, "RED:tampered:"));

    Config other = cfg;
    other.seed += 1u;
    err.clear();
    CHECK(!verify_receipt(r, env, other, &err));
    CHECK(starts_with(err, "RED:tampered:"));

    Environment other_env = env;
    other_env.success_energy -= 0.1;
    err.clear();
    CHECK(!verify_receipt(r, other_env, cfg, &err));
    CHECK(starts_with(err, "RED:tampered:"));

    // Failure receipts are still sealed and verifiable.
    Config tiny = base_config();
    tiny.max_evaluations = 1u;
    Receipt f = run(env, tiny);
    CHECK(status_is_nodata(f.status));
    check_verified(env, tiny, f, "budget-receipt");
}

void test_multi_branch_search_beats_single_controls() {
    Environment env = make_synthetic_environment(SyntheticTask::MultiBranch, 0u, 8u);
    Config cfg = base_config();
    cfg.max_loops = 12u;

    Config search_cfg = cfg;
    search_cfg.method = Method::BeamRecombine;
    Receipt search = run(env, search_cfg);
    Config banach_cfg = cfg;
    banach_cfg.method = Method::BanachSingle;
    Receipt banach = run(env, banach_cfg);
    Config heun_cfg = cfg;
    heun_cfg.method = Method::HeunSingle;
    Receipt heun = run(env, heun_cfg);
    Config greedy_cfg = cfg;
    greedy_cfg.method = Method::GreedyBeam;
    Receipt greedy = run(env, greedy_cfg);
    Config fixed_cfg = cfg;
    fixed_cfg.method = Method::FixedDepth;
    Receipt fixed = run(env, fixed_cfg);

    CHECK(status_is_ok(search.status));
    CHECK(search.solved);
    CHECK_EQ(search.stop_reason, StopReason::Solved);
    CHECK(search.final_energy <= env.success_energy);
    CHECK(search.final_diversity > 0.01);

    CHECK(status_is_ok(banach.status));
    CHECK(!banach.solved);
    CHECK_EQ(banach.method, Method::BanachSingle);
    CHECK(banach.final_energy > env.success_energy);
    CHECK(!banach.final_beam.empty());
    CHECK_EQ(banach.final_diversity, 0.0);

    CHECK(status_is_ok(heun.status));
    CHECK(!heun.solved);
    CHECK_EQ(heun.method, Method::HeunSingle);
    CHECK(heun.final_energy > env.success_energy);

    CHECK(status_is_ok(greedy.status));
    CHECK(!greedy.solved);
    CHECK_EQ(greedy.method, Method::GreedyBeam);
    CHECK_EQ(greedy.final_diversity, 0.0);
    CHECK(greedy.final_energy > env.success_energy);

    CHECK(status_is_ok(fixed.status));
    CHECK(!fixed.solved);
    CHECK_EQ(fixed.method, Method::FixedDepth);
    CHECK_EQ(fixed.stop_reason, StopReason::FixedDepth);
    CHECK_EQ(fixed.evaluations, cfg.fixed_depth + 1u);

    // SYNTHETIC comparison: search discovers the deep branch while single
    // trajectories remain local, and beam diversity/recombination beats greedy.
    CHECK(search.final_energy < banach.final_energy);
    CHECK(search.final_energy < greedy.final_energy);
    CHECK(search.evaluations > banach.evaluations);
    CHECK(search.candidates_evaluated > 1u);
    CHECK(search.candidates_rejected > 0u);
    CHECK(search.loops_completed <= cfg.max_loops);

    check_verified(env, search_cfg, search, "search");
    check_verified(env, banach_cfg, banach, "banach");
    check_verified(env, heun_cfg, heun, "heun");
    check_verified(env, greedy_cfg, greedy, "greedy");
    check_verified(env, fixed_cfg, fixed, "fixed");
}

void test_associative_recombination_is_causal() {
    Environment env = make_synthetic_environment(SyntheticTask::Associative, 0u, 8u);
    Config cfg = base_config();
    cfg.max_loops = 12u;

    Config search_cfg = cfg;
    search_cfg.method = Method::BeamRecombine;
    Receipt search = run(env, search_cfg);
    Config banach_cfg = cfg;
    banach_cfg.method = Method::BanachSingle;
    Receipt banach = run(env, banach_cfg);
    Config greedy_cfg = cfg;
    greedy_cfg.method = Method::GreedyBeam;
    Receipt greedy = run(env, greedy_cfg);
    Config norecomb_cfg = cfg;
    norecomb_cfg.method = Method::BeamRecombine;
    norecomb_cfg.enable_recombination = false;
    Receipt norecomb = run(env, norecomb_cfg);

    CHECK(status_is_ok(search.status));
    CHECK(search.solved);
    CHECK(search.final_energy <= env.success_energy);
    CHECK(search.recombinations_accepted >= 1u);
    CHECK(search.recombinations_rolled_back > 0u);
    CHECK(search.final_diversity > 0.1);

    CHECK(status_is_ok(banach.status));
    CHECK(!banach.solved);
    CHECK(banach.final_energy > env.success_energy);
    CHECK_EQ(banach.final_diversity, 0.0);

    CHECK(status_is_ok(greedy.status));
    CHECK(!greedy.solved);
    CHECK(greedy.final_energy > env.success_energy);
    CHECK_EQ(greedy.final_diversity, 0.0);

    // Matched ablation: turning recombination off removes the search advantage
    // on this complementary-partial-attractor fixture.
    CHECK(status_is_ok(norecomb.status));
    CHECK(!norecomb.solved);
    CHECK_EQ(norecomb.recombinations_attempted, 0u);
    CHECK(search.final_energy < norecomb.final_energy);
    CHECK(search.final_energy < greedy.final_energy);

    check_verified(env, search_cfg, search, "assoc-search");
    check_verified(env, banach_cfg, banach, "assoc-banach");
    check_verified(env, greedy_cfg, greedy, "assoc-greedy");
    check_verified(env, norecomb_cfg, norecomb, "assoc-norecomb");
}

void test_retrieval_and_unimodal_parity() {
    // Retrieval gate: search opens the gate; single Banach decays without it.
    Environment ret = make_synthetic_environment(SyntheticTask::Retrieval, 0u, 8u);
    Config cfg = base_config();
    cfg.max_loops = 12u;
    Config scfg = cfg;
    scfg.method = Method::BeamRecombine;
    Receipt s = run(ret, scfg);
    Config bcfg = cfg;
    bcfg.method = Method::BanachSingle;
    Receipt b = run(ret, bcfg);
    Config gcfg = cfg;
    gcfg.method = Method::GreedyBeam;
    Receipt g = run(ret, gcfg);

    CHECK(status_is_ok(s.status));
    CHECK(s.solved);
    CHECK(s.final_energy <= ret.success_energy);
    CHECK(s.final_residual <= ret.success_residual);
    CHECK(s.final_latent_error < 0.2);
    CHECK(status_is_ok(b.status));
    CHECK(!b.solved);
    CHECK(b.final_energy > ret.success_energy);
    CHECK(b.final_energy > 0.5 * s.final_energy);
    CHECK(status_is_ok(g.status));
    CHECK(g.solved); // simple gate: greedy best-of-B finds it too (honest parity)
    CHECK_EQ(g.final_diversity, 0.0);

    check_verified(ret, scfg, s, "retrieval-search");
    check_verified(ret, bcfg, b, "retrieval-banach");
    check_verified(ret, gcfg, g, "retrieval-greedy");

    // Unimodal contraction: honest parity/single-trajectory advantage. Search
    // still solves, but exploration costs many more evaluations and yields no
    // decisive residual win over the matched Banach control.
    Environment uni = make_synthetic_environment(SyntheticTask::Unimodal, 0u, 8u);
    Config ucfg = base_config();
    ucfg.max_loops = 12u;
    Config uscfg = ucfg;
    uscfg.method = Method::BeamRecombine;
    Receipt us = run(uni, uscfg);
    Config ubcfg = ucfg;
    ubcfg.method = Method::BanachSingle;
    Receipt ub = run(uni, ubcfg);
    CHECK(status_is_ok(us.status));
    CHECK(status_is_ok(ub.status));
    CHECK(us.solved);
    CHECK(ub.solved);
    CHECK(us.final_energy <= uni.success_energy);
    CHECK(ub.final_energy <= uni.success_energy);
    CHECK(ub.evaluations < us.evaluations / 4u);
    CHECK(ub.final_residual <= us.final_residual + 0.01);
    CHECK(us.loops_completed == ub.loops_completed);
    check_verified(uni, uscfg, us, "unimodal-search");
    check_verified(uni, ubcfg, ub, "unimodal-banach");
}

void test_optimization_and_random_trap_negative() {
    Environment opt = make_synthetic_environment(SyntheticTask::Optimization, 0u, 8u);
    Config cfg = base_config();
    cfg.max_loops = 16u;
    Config scfg = cfg;
    scfg.method = Method::BeamRecombine;
    Receipt s = run(opt, scfg);
    Config bcfg = cfg;
    bcfg.method = Method::BanachSingle;
    Receipt b = run(opt, bcfg);
    Config gcfg = cfg;
    gcfg.method = Method::GreedyBeam;
    Receipt g = run(opt, gcfg);

    CHECK(status_is_ok(s.status));
    CHECK(s.solved);
    CHECK(s.final_energy <= opt.success_energy);
    CHECK(s.recombinations_accepted >= 1u);
    CHECK(s.final_diversity > 0.01);
    CHECK(status_is_ok(b.status));
    CHECK(!b.solved);
    CHECK(b.final_energy > opt.success_energy);
    CHECK(status_is_ok(g.status));
    CHECK(!g.solved);
    CHECK(g.final_energy > opt.success_energy);
    CHECK(s.final_energy < b.final_energy);
    CHECK(s.final_energy < g.final_energy);
    check_verified(opt, scfg, s, "opt-search");
    check_verified(opt, bcfg, b, "opt-banach");
    check_verified(opt, gcfg, g, "opt-greedy");

    // Random-trap control: deterministic pseudo-random wells with an
    // unreachable success threshold. Every method must report honest negative.
    Environment trap = make_synthetic_environment(SyntheticTask::RandomTrap, 0u, 8u);
    Config tcfg = base_config();
    tcfg.max_loops = 10u;
    const Method methods[] = {
        Method::BeamRecombine, Method::BanachSingle, Method::HeunSingle,
        Method::GreedyBeam, Method::FixedDepth};
    for (Method m : methods) {
        Config c = tcfg;
        c.method = m;
        Receipt r = run(trap, c);
        CHECK(status_is_ok(r.status));
        CHECK(!r.solved);
        CHECK(r.has_final_state);
        CHECK(r.final_energy > trap.success_energy + 0.1);
        check_verified(trap, c, r, "random-trap");
    }
}

void test_restart_and_rollback_controls() {
    Environment trap = make_synthetic_environment(SyntheticTask::RandomTrap, 3u, 8u);
    Config cfg = base_config();
    cfg.max_loops = 8u;
    cfg.restart_patience = 1u;
    cfg.stagnation_patience = 8u;
    cfg.max_restarts = 2u;
    cfg.convergence_delta = 0.05;
    cfg.max_evaluations = 2000u;
    Receipt a = run(trap, cfg);
    Receipt b = run(trap, cfg);
    CHECK(status_is_ok(a.status));
    CHECK(!a.solved);
    CHECK_EQ(a.restarts, 2u);
    CHECK_EQ(a.method, Method::BeamRecombine);
    CHECK_EQ(a.receipt_sha256, b.receipt_sha256);
    check_verified(trap, cfg, a, "restart");

    Config off = cfg;
    off.enable_restart = false;
    Receipt c = run(trap, off);
    CHECK(status_is_ok(c.status));
    CHECK_EQ(c.restarts, 0u);
    CHECK(c.receipt_sha256 != a.receipt_sha256);

    Config disable_recomb = base_config();
    disable_recomb.enable_recombination = false;
    disable_recomb.max_loops = 12u;
    Environment assoc =
            make_synthetic_environment(SyntheticTask::Associative, 0u, 8u);
    Receipt nr = run(assoc, disable_recomb);
    CHECK(!nr.solved);
    Receipt r = run(assoc, base_config());
    CHECK(r.solved);
    CHECK(r.recombinations_rolled_back > 0u);
    CHECK(r.recombinations_accepted >= 1u);
    CHECK(r.candidates_rejected > 0u);
}

void test_verifier_judge_paths() {
    struct JudgeCtx {
        int mode = 0;
        double score = 0.9;
        uint32_t calls = 0u;
        bool saw_request_hash = false;
    };
    auto judge_cb = [](const JudgeRequest & req, JudgeOutput & out,
                       void * vp) -> CallbackStatus {
        JudgeCtx * ctx = static_cast<JudgeCtx *>(vp);
        ++ctx->calls;
        if (is_sha256_hex(req.state_sha256)) ctx->saw_request_hash = true;
        out.judge_id = "independent-judge";
        out.score = ctx->score;
        switch (ctx->mode) {
        case 0: return CallbackStatus::Ok;
        case 1: return CallbackStatus::Missing;
        case 2: return CallbackStatus::Error;
        case 3:
            out.score = std::numeric_limits<double>::quiet_NaN();
            return CallbackStatus::Ok;
        case 4:
            out.score = 1.5;
            return CallbackStatus::Ok;
        case 5:
            out.judge_id = "other-judge";
            return CallbackStatus::Ok;
        case 6:
            out.judge_id = "looped-reasoner";
            return CallbackStatus::Ok;
        default: return CallbackStatus::Error;
        }
    };

    Environment env = make_synthetic_environment(SyntheticTask::Unimodal, 0u, 8u);
    Config cfg = base_config();
    cfg.max_loops = 12u;
    cfg.max_evaluations = 2000u;
    cfg.require_verifier = true;

    // Missing callback configured as required -> typed NODATA.
    Receipt missing_cb = run(env, cfg);
    CHECK_EQ(missing_cb.status, Status::NoDataMissingVerifier);
    CHECK_EQ(std::string(status_token(missing_cb.status)),
             std::string("NODATA:missing-verifier"));
    CHECK(!missing_cb.has_final_state);
    check_verified(env, cfg, missing_cb, "missing-verifier-cb");

    JudgeCtx jctx;
    cfg.judge = judge_cb;
    cfg.judge_ctx = &jctx;

    jctx.mode = 0;
    jctx.score = 0.9;
    Receipt ok = run(env, cfg);
    CHECK(status_is_ok(ok.status));
    CHECK(ok.solved);
    CHECK(ok.used_verifier);
    CHECK(ok.verifier_passed);
    CHECK(ok.verifier_calls >= 1u);
    CHECK(jctx.calls >= 1u);
    CHECK(jctx.saw_request_hash);
    check_verified(env, cfg, ok, "judge-ok");

    jctx.calls = 0u;
    jctx.mode = 0;
    jctx.score = 0.1;
    Receipt low = run(env, cfg);
    CHECK(status_is_ok(low.status));
    CHECK(!low.solved);
    CHECK(low.used_verifier);
    CHECK(!low.verifier_passed);
    CHECK(low.verifier_calls >= 1u);
    check_verified(env, cfg, low, "judge-low");

    jctx.mode = 1;
    Receipt jm = run(env, cfg);
    CHECK_EQ(jm.status, Status::NoDataMissingVerifier);
    CHECK_EQ(std::string(status_token(jm.status)),
             std::string("NODATA:missing-verifier"));
    check_verified(env, cfg, jm, "judge-missing");

    jctx.mode = 2;
    Receipt je = run(env, cfg);
    CHECK_EQ(je.status, Status::NoDataVerifierUnavailable);
    CHECK_EQ(std::string(status_token(je.status)),
             std::string("NODATA:verifier-unavailable"));
    check_verified(env, cfg, je, "judge-error");

    jctx.mode = 3;
    Receipt jn = run(env, cfg);
    CHECK_EQ(jn.status, Status::RedNonFinite);
    CHECK_EQ(std::string(status_token(jn.status)),
             std::string("RED:non-finite"));
    check_verified(env, cfg, jn, "judge-nonfinite");

    jctx.mode = 4;
    Receipt jo = run(env, cfg);
    CHECK_EQ(jo.status, Status::RedVerifierInvalidScore);
    CHECK_EQ(std::string(status_token(jo.status)),
             std::string("RED:verifier-invalid-score"));
    check_verified(env, cfg, jo, "judge-oob");

    jctx.mode = 5;
    Receipt jw = run(env, cfg);
    CHECK_EQ(jw.status, Status::RedVerifierNotIndependent);
    CHECK_EQ(std::string(status_token(jw.status)),
             std::string("RED:verifier-not-independent"));
    check_verified(env, cfg, jw, "judge-wrong-id");

    jctx.mode = 6;
    Receipt jp = run(env, cfg);
    CHECK_EQ(jp.status, Status::RedVerifierNotIndependent);
    check_verified(env, cfg, jp, "judge-producer-id");
}

struct CustomCtx {
    int mode = 0;
    uint32_t transition_calls = 0u;
    uint32_t score_calls = 0u;
};

CallbackStatus custom_transition(const TransitionRequest & req,
                                 TransitionOutput & out, void * vp) {
    CustomCtx * ctx = static_cast<CustomCtx *>(vp);
    ++ctx->transition_calls;
    switch (ctx->mode) {
    case 1:
        out.next_state.assign(req.dim,
                              std::numeric_limits<double>::quiet_NaN());
        return CallbackStatus::Ok;
    case 2:
        out.next_state.assign(req.dim, 1.0e6);
        return CallbackStatus::Ok;
    case 3:
        return CallbackStatus::Diverged;
    case 4:
        return CallbackStatus::Tamper;
    case 5:
        return CallbackStatus::Error;
    case 6:
        out.next_state.assign(req.dim > 0u ? req.dim - 1u : 0u, 0.0);
        return CallbackStatus::Ok;
    case 7:
        return CallbackStatus::Missing;
    case 8:
        return CallbackStatus::NonFinite;
    default:
        break;
    }
    out.next_state.resize(req.dim);
    for (uint32_t i = 0; i < req.dim; ++i) {
        out.next_state[i] = 0.5 * req.state[i];
    }
    return CallbackStatus::Ok;
}

CallbackStatus custom_score(const ScoreRequest & req, ScoreOutput & out,
                            void * vp) {
    CustomCtx * ctx = static_cast<CustomCtx *>(vp);
    ++ctx->score_calls;
    double sum = 0.0;
    for (uint32_t i = 0; i < req.dim; ++i) {
        sum += req.state[i] * req.state[i];
    }
    out.energy = 0.5 * sum;
    out.error = std::sqrt(sum);
    if (ctx->mode == 9) {
        out.energy = std::numeric_limits<double>::quiet_NaN();
    } else if (ctx->mode == 10) {
        return CallbackStatus::Diverged;
    }
    return CallbackStatus::Ok;
}

Environment make_custom(CustomCtx & ctx) {
    Environment e;
    e.task_id = "synthetic:custom-contraction";
    e.synthetic_task = SyntheticTask::Custom;
    e.dim = 2u;
    e.initial_state = {2.0, -1.0};
    e.success_energy = 0.02;
    e.success_residual = 0.1;
    e.transition = custom_transition;
    e.score = custom_score;
    e.ctx = &ctx;
    return e;
}

void test_fail_closed_budget_nonfinite_divergence_callbacks() {
    Environment env = make_synthetic_environment(SyntheticTask::MultiBranch, 0u, 8u);
    Config cfg = base_config();
    cfg.max_loops = 12u;

    // Evaluation budget exhaustion -> typed NODATA, sealed receipt.
    Config eval_budget = cfg;
    eval_budget.max_evaluations = 1u;
    Receipt eb = run(env, eval_budget);
    CHECK_EQ(eb.status, Status::NoDataBudgetExhausted);
    CHECK_EQ(std::string(status_token(eb.status)),
             std::string("NODATA:budget-exhausted"));
    CHECK_EQ(eb.stop_reason, StopReason::BudgetEvaluations);
    CHECK_EQ(eb.evaluations, 1u);
    CHECK(!eb.has_final_state);
    CHECK(!eb.solved);
    check_verified(env, eval_budget, eb, "eval-budget");

    // Byte budget exhaustion -> typed NODATA (stop reason distinguishes bytes).
    Config byte_budget = cfg;
    byte_budget.max_bytes = logical_evaluation_bytes(8u);
    Receipt bb = run(env, byte_budget);
    CHECK_EQ(bb.status, Status::NoDataBudgetExhausted);
    CHECK_EQ(bb.stop_reason, StopReason::BudgetBytes);
    CHECK_EQ(bb.bytes_used, logical_evaluation_bytes(8u));
    check_verified(env, byte_budget, bb, "byte-budget");

    Config no_bytes = cfg;
    no_bytes.max_bytes = 1u;
    Receipt nb = run(env, no_bytes);
    CHECK_EQ(nb.status, Status::NoDataBudgetExhausted);
    CHECK_EQ(nb.stop_reason, StopReason::BudgetBytes);
    CHECK_EQ(nb.bytes_used, 0u);
    check_verified(env, no_bytes, nb, "no-byte-budget");

    // Invalid config / environment / non-finite input gates.
    Config bad_cfg = cfg;
    bad_cfg.beam_width = 0u;
    Receipt bc = run(env, bad_cfg);
    CHECK_EQ(bc.status, Status::NoDataInvalidConfig);
    check_verified(env, bad_cfg, bc, "invalid-config");

    bad_cfg = cfg;
    bad_cfg.perturbation_scale =
            std::numeric_limits<double>::quiet_NaN();
    Receipt bn = run(env, bad_cfg);
    CHECK_EQ(bn.status, Status::RedNonFinite);
    check_verified(env, bad_cfg, bn, "nonfinite-config");

    Environment bad_env = env;
    bad_env.dim = 3u; // initial_state still 8 -> size mismatch
    Receipt be = run(bad_env, cfg);
    CHECK_EQ(be.status, Status::NoDataInvalidEnvironment);
    check_verified(bad_env, cfg, be, "invalid-env");

    Environment nf_env = env;
    nf_env.initial_state[0] = std::numeric_limits<double>::infinity();
    Receipt nf = run(nf_env, cfg);
    CHECK_EQ(nf.status, Status::RedNonFinite);
    check_verified(nf_env, cfg, nf, "nonfinite-env");

    Environment custom_missing;
    custom_missing.task_id = "custom-missing";
    custom_missing.synthetic_task = SyntheticTask::Custom;
    custom_missing.dim = 2u;
    custom_missing.initial_state = {1.0, 0.0};
    custom_missing.success_energy = 0.1;
    Receipt cm = run(custom_missing, cfg);
    CHECK_EQ(cm.status, Status::NoDataInvalidEnvironment);

    // Custom callback failure modes.
    CustomCtx ctx;
    Config ccfg = base_config();
    ccfg.max_loops = 6u;
    ccfg.max_evaluations = 64u;

    Environment good = make_custom(ctx);
    Receipt gr = run(good, ccfg);
    CHECK(status_is_ok(gr.status));
    CHECK(gr.solved);
    CHECK(gr.evaluations >= 1u);
    CHECK(ctx.transition_calls >= 1u);
    CHECK(ctx.score_calls >= 1u);
    check_verified(good, ccfg, gr, "custom-good");

    Receipt br = run_banach_single(good, ccfg);
    CHECK_EQ(br.method, Method::BanachSingle);
    CHECK(status_is_ok(br.status));
    CHECK(br.solved);
    Config bccfg = ccfg;
    bccfg.method = Method::BanachSingle;
    check_verified(good, bccfg, br, "custom-wrapper");

    struct Case {
        int mode;
        Status expect;
        const char * token;
    };
    const Case cases[] = {
        {1, Status::RedNonFinite, "RED:non-finite"},
        {2, Status::RedDiverged, "RED:diverged"},
        {3, Status::RedDiverged, "RED:diverged"},
        {4, Status::RedTamper, "RED:tampered"},
        {5, Status::NoDataCallbackFailed, "NODATA:callback-failed"},
        {6, Status::RedCallbackShape, "RED:callback-shape"},
        {7, Status::NoDataCallbackFailed, "NODATA:callback-failed"},
        {8, Status::RedNonFinite, "RED:non-finite"},
        {9, Status::RedNonFinite, "RED:non-finite"},
        {10, Status::RedDiverged, "RED:diverged"},
    };
    for (const Case & tc : cases) {
        CustomCtx cctx;
        cctx.mode = tc.mode;
        Environment ce = make_custom(cctx);
        Receipt r = run(ce, ccfg);
        CHECK_EQ(r.status, tc.expect);
        CHECK_EQ(std::string(status_token(r.status)),
                 std::string(tc.token));
        CHECK(!r.has_final_state);
        CHECK(!r.solved);
        check_verified(ce, ccfg, r, "custom-fail");
    }
}

} // namespace

int main() {
    std::printf("SYNTHETIC latent_loop_search fixtures "
                "(classical CPU only; no quantum/consciousness claim)\n");
    test_scope_tokens_sha_and_determinism();
    test_tamper_and_receipt_binding();
    test_multi_branch_search_beats_single_controls();
    test_associative_recombination_is_causal();
    test_retrieval_and_unimodal_parity();
    test_optimization_and_random_trap_negative();
    test_restart_and_rollback_controls();
    test_verifier_judge_paths();
    test_fail_closed_budget_nonfinite_divergence_callbacks();
    std::printf("latent_loop_search tests: %d passed, %d failed\n",
                g_tr.passed, g_tr.failed);
    return g_tr.failed == 0 ? 0 : 1;
}
