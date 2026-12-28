// Standalone C++17 unit test for cyber_llama::sheaf.
// No network, no secrets, no external framework. All fixtures are synthetic.
//
// Covers: a consistent global section (PASS, H^1 = 0 on a tree), a planted
// inconsistent cycle with a dual certificate and an independent replay, the
// torsion obstruction (composite-modulus certificate), inconsistent but
// locally satisfiable evidence, typed NODATA cases, tampered and forged
// certificates, determinism, size bounds, arithmetic overflow, matched
// identity-map / Tarjan / local-consistency controls, and the no-fabricated-
// pass law. Classical discrete mathematics only: no quantum or physical claim.

#include "cyber_llama/sheaf_evidence.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <string>
#include <utility>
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
            std::fprintf(stderr, "  [FAIL] %s:%d: %s%s%s\n", file, line, expr,
                         msg.empty() ? "" : " -- ", msg.c_str());
        }
    }
};

TestRunner g_tr;
#define CHECK(expr) g_tr.check((expr), #expr, __FILE__, __LINE__)
#define CHECK_MSG(expr, msg) g_tr.check((expr), #expr, __FILE__, __LINE__, (msg))

using namespace cyber_llama::sheaf;

IntMatrix mat(uint32_t rows, uint32_t cols, std::vector<i64> values) {
    IntMatrix m;
    m.rows = rows;
    m.cols = cols;
    m.values = std::move(values);
    return m;
}

IntMatrix eye(uint32_t dim) { return identity_matrix(dim); }
IntMatrix one() { return mat(1, 1, {1}); }
IntMatrix scalar(i64 x) { return mat(1, 1, {x}); }

Edge make_edge(std::string id, uint32_t u, uint32_t v, uint32_t dim, IntMatrix ru, IntMatrix rv,
               EdgeConstraint kind = EdgeConstraint::Equal, std::vector<i64> rhs = {}) {
    Edge e;
    e.id = std::move(id);
    e.u = u;
    e.v = v;
    e.dim = dim;
    e.restrict_u = std::move(ru);
    e.restrict_v = std::move(rv);
    e.constraint = kind;
    e.rhs = std::move(rhs);
    return e;
}

SheafSpec path_spec() {
    SheafSpec spec;
    spec.name = "synthetic-path";
    spec.vertices = {{"v0", 1}, {"v1", 1}, {"v2", 1}};
    spec.edges.push_back(make_edge("e01", 0, 1, 1, one(), one()));
    spec.edges.push_back(make_edge("e12", 1, 2, 1, one(), one()));
    return spec;
}

SheafSpec triangle_inconsistent() {
    SheafSpec spec;
    spec.name = "synthetic-triangle";
    spec.vertices = {{"a", 1}, {"b", 1}, {"c", 1}};
    spec.edges.push_back(make_edge("ab", 0, 1, 1, one(), one(), EdgeConstraint::RequiredDiff, {1}));
    spec.edges.push_back(make_edge("bc", 1, 2, 1, one(), one(), EdgeConstraint::RequiredDiff, {1}));
    spec.edges.push_back(make_edge("ca", 2, 0, 1, one(), one(), EdgeConstraint::RequiredDiff, {1}));
    return spec;
}

// Independent replay of the dual certificate identities, using only the
// coboundary assembly (never the certificate verifier and never the SNF).
bool independent_rational_witness(const SheafSpec & spec, const std::vector<i64> & lambda) {
    Coboundary cob;
    std::string status;
    if (!build_coboundary(spec, cob, status)) return false;
    const uint32_t m = cob.delta0.rows;
    const uint32_t n = cob.delta0.cols;
    if (lambda.size() != m) return false;
    for (uint32_t j = 0; j < n; ++j) {
        __int128 acc = 0;
        for (uint32_t i = 0; i < m; ++i) {
            acc += (__int128)lambda[i] * (__int128)cob.delta0.values[(size_t)i * n + j];
        }
        if (acc != 0) return false;
    }
    __int128 bacc = 0;
    for (uint32_t i = 0; i < m; ++i) bacc += (__int128)lambda[i] * (__int128)cob.rhs[i];
    return bacc != 0;
}

bool independent_modular_witness(const SheafSpec & spec, i64 q,
                                 const std::vector<i64> & lambda) {
    Coboundary cob;
    std::string status;
    if (!build_coboundary(spec, cob, status)) return false;
    const uint32_t m = cob.delta0.rows;
    const uint32_t n = cob.delta0.cols;
    if (q < 2 || lambda.size() != m) return false;
    for (uint32_t j = 0; j < n; ++j) {
        __int128 acc = 0;
        for (uint32_t i = 0; i < m; ++i) {
            acc += (__int128)lambda[i] * (__int128)cob.delta0.values[(size_t)i * n + j];
        }
        if (acc % (__int128)q != 0) return false;
    }
    __int128 bacc = 0;
    for (uint32_t i = 0; i < m; ++i) bacc += (__int128)lambda[i] * (__int128)cob.rhs[i];
    return bacc % (__int128)q != 0;
}

// -----------------------------------------------------------------------------
// Tests
// -----------------------------------------------------------------------------

void test_consistent_global_section() {
    // A tree with identity maps: H^0 = 1, H^1 = 0, every section is global.
    SheafSpec spec = path_spec();
    GateResult r = evaluate(spec);
    CHECK(r.status == "PASS");
    CHECK(r.pass());
    CHECK(r.code == Code::Pass);
    CHECK(r.cohomology.h1_free_rank == 0);
    CHECK(r.cohomology.h0_dim == 1);
    CHECK(r.cohomology.delta0_rank == 2);
    CHECK(r.cohomology.torsion_invariants.empty());
    CHECK(!r.cohomology.inconsistent);
    CHECK(r.cohomology.has_global_section);
    CHECK(r.cohomology.global_section.size() == 3);
    if (r.cohomology.global_section.size() == 3) {
        CHECK(r.cohomology.global_section[0] == r.cohomology.global_section[1]);
        CHECK(r.cohomology.global_section[1] == r.cohomology.global_section[2]);
    }
    CHECK(verify_global_section(spec, r.cohomology.global_section).ok);
    CHECK(r.controls.status == "PASS");
    CHECK(r.controls.identity_applicable);
    CHECK(r.controls.identity_rank_agrees);
    CHECK(r.controls.components_agree);
    CHECK(r.controls.locally_consistent);
    CHECK(r.controls.local_global_agree);
    CHECK(!r.receipt.empty());
    CHECK(r.receipt_digest == sha256_hex(r.receipt));

    // Non-trivial restriction maps, still consistent: kernel dimension 3.
    SheafSpec wide;
    wide.name = "synthetic-wide";
    wide.vertices = {{"u", 2}, {"v", 2}};
    wide.edges.push_back(make_edge("e", 0, 1, 1, mat(1, 2, {1, 0}), mat(1, 2, {0, 1}),
                                   EdgeConstraint::RequiredDiff, {0}));
    GateResult rw = evaluate(wide);
    CHECK(rw.status == "PASS");
    CHECK(rw.cohomology.h0_dim == 3);
    CHECK(rw.cohomology.h1_free_rank == 0);
    CHECK(verify_global_section(wide, rw.cohomology.global_section).ok);

    // RequiredDiff whose rhs is in the image: 2 x_v - x_u = 3.
    SheafSpec affine = path_spec();
    affine.vertices = {{"v0", 1}, {"v1", 1}};
    affine.edges.clear();
    affine.edges.push_back(make_edge("e", 0, 1, 1, one(), scalar(2),
                                     EdgeConstraint::RequiredDiff, {3}));
    GateResult ra = evaluate(affine);
    CHECK(ra.status == "PASS");
    CHECK(ra.cohomology.has_global_section);
    CHECK(verify_global_section(affine, ra.cohomology.global_section).ok);
    if (ra.cohomology.global_section.size() == 2) {
        CHECK(ra.cohomology.global_section[1] * 2 - ra.cohomology.global_section[0] == 3);
    }

    // A wrong section is rejected.
    std::vector<i64> wrong(ra.cohomology.global_section.size(), 0);
    if (!wrong.empty()) wrong[0] = 1;
    CHECK(verify_global_section(affine, wrong).status == "RED:section-invalid");

    // Splitting a section by vertex.
    auto parts = split_section(spec, r.cohomology.global_section);
    CHECK(parts.size() == 3);
    CHECK(split_section(spec, {0}).empty());
}

void test_planted_inconsistent_cycle() {
    // Triangle with unit differences summing to 3 != 0 around the cycle.
    SheafSpec spec = triangle_inconsistent();
    GateResult r = evaluate(spec);
    CHECK(r.status == "CONTRADICTION");
    CHECK(r.code == Code::Contradiction);
    CHECK(!r.pass());
    CHECK(r.cohomology.inconsistent);
    CHECK(!r.cohomology.b_in_saturation);
    CHECK(r.cohomology.h0_dim == 1);
    CHECK(r.cohomology.h1_free_rank == 1);
    CHECK(r.cohomology.torsion_invariants.empty());
    CHECK(r.certificates.size() == 1);
    if (r.certificates.size() == 1) {
        const Certificate & cert = r.certificates[0];
        CHECK(cert.kind == CertificateKind::Rational);
        CHECK(cert.modulus == 0);
        CHECK(!cert.torsion);
        CHECK(cert.lambda.size() == 3);
        CHECK(cert.target_digest == spec_digest(spec));
        CertificateCheck check = verify_certificate(spec, cert);
        CHECK(check.ok);
        CHECK(check.status == "PASS");
        // Independent replay of the same identities.
        CHECK(independent_rational_witness(spec, cert.lambda));
    }
    CHECK(r.controls.locally_consistent);
    CHECK(r.controls.status == "PASS");

    // The same graph with a consistent rhs on a spanning tree plus the closing
    // edge adjusted: 1, 1, -2 sums to zero.
    SheafSpec consistent = triangle_inconsistent();
    consistent.edges[2].rhs[0] = -2;
    GateResult rc = evaluate(consistent);
    CHECK(rc.status == "PASS");
    CHECK(verify_global_section(consistent, rc.cohomology.global_section).ok);
}

void test_torsion_obstruction() {
    // 2 x_v = 1: no integer solution, rhs is in the Q-span, H^1 = Z/2.
    SheafSpec spec;
    spec.name = "synthetic-torsion";
    spec.vertices = {{"v0", 1}, {"v1", 1}};
    spec.edges.push_back(make_edge("e", 0, 1, 1, scalar(0), scalar(2),
                                   EdgeConstraint::RequiredDiff, {1}));
    GateResult r = evaluate(spec);
    CHECK(r.status == "CONTRADICTION");
    CHECK(r.cohomology.inconsistent);
    CHECK(r.cohomology.b_in_saturation);
    CHECK(r.cohomology.torsion_invariants.size() == 1);
    if (r.cohomology.torsion_invariants.size() == 1) {
        CHECK(r.cohomology.torsion_invariants[0] == 2);
    }
    CHECK(r.cohomology.h0_dim == 1);
    CHECK(r.cohomology.h1_free_rank == 0);
    CHECK(r.certificates.size() == 1);
    if (r.certificates.size() == 1) {
        const Certificate & cert = r.certificates[0];
        CHECK(cert.kind == CertificateKind::Modular);
        CHECK(cert.modulus == 2);
        CHECK(cert.torsion);
        CHECK(verify_certificate(spec, cert).ok);
        CHECK(independent_modular_witness(spec, cert.modulus, cert.lambda));
    }

    // 4 x_v = 2: no prime detects it, the composite modulus 4 does.
    SheafSpec four;
    four.name = "synthetic-torsion-four";
    four.vertices = {{"v0", 1}, {"v1", 1}};
    four.edges.push_back(make_edge("e", 0, 1, 1, scalar(0), scalar(4),
                                   EdgeConstraint::RequiredDiff, {2}));
    GateResult r4 = evaluate(four);
    CHECK(r4.status == "CONTRADICTION");
    CHECK(r4.cohomology.b_in_saturation);
    CHECK(r4.cohomology.torsion_invariants.size() == 1);
    if (r4.cohomology.torsion_invariants.size() == 1) {
        CHECK(r4.cohomology.torsion_invariants[0] == 4);
    }
    CHECK(r4.certificates.size() == 1);
    if (r4.certificates.size() == 1) {
        CHECK(r4.certificates[0].modulus == 4);
        CHECK(verify_certificate(four, r4.certificates[0]).ok);
        CHECK(independent_modular_witness(four, 4, r4.certificates[0].lambda));
        // A prime modulus cannot witness this obstruction.
        Certificate prime_cert = r4.certificates[0];
        prime_cert.modulus = 2;
        prime_cert.lambda = {1};
        CHECK(verify_certificate(four, prime_cert).status == "RED:certificate-invalid");
    }

    // A self-loop with diag(2, 3): the SNF normalizes to diag(1, 6), so
    // H^1 torsion is Z/6 (isomorphic to Z/2 + Z/3).
    SheafSpec multi;
    multi.name = "synthetic-torsion-multi";
    multi.vertices = {{"v", 2}};
    multi.edges.push_back(make_edge("loop", 0, 0, 2, zero_matrix(2, 2),
                                    mat(2, 2, {2, 0, 0, 3})));
    GateResult rm = evaluate(multi);
    CHECK(rm.status == "PASS");
    CHECK(rm.cohomology.h0_dim == 0);
    CHECK(rm.cohomology.h1_free_rank == 0);
    CHECK(rm.cohomology.torsion_invariants.size() == 1);
    if (rm.cohomology.torsion_invariants.size() == 1) {
        CHECK(rm.cohomology.torsion_invariants[0] == 6);
    }
}

void test_locally_ok_globally_inconsistent() {
    // 4-cycle, unit differences all +1: every edge is solvable alone, the
    // cycle is not.
    SheafSpec spec;
    spec.name = "synthetic-local-global";
    spec.vertices = {{"v0", 1}, {"v1", 1}, {"v2", 1}, {"v3", 1}};
    spec.edges.push_back(make_edge("e01", 0, 1, 1, one(), one(), EdgeConstraint::RequiredDiff, {1}));
    spec.edges.push_back(make_edge("e12", 1, 2, 1, one(), one(), EdgeConstraint::RequiredDiff, {1}));
    spec.edges.push_back(make_edge("e23", 2, 3, 1, one(), one(), EdgeConstraint::RequiredDiff, {1}));
    spec.edges.push_back(make_edge("e30", 3, 0, 1, one(), one(), EdgeConstraint::RequiredDiff, {1}));
    GateResult r = evaluate(spec);
    CHECK(r.status == "CONTRADICTION");
    CHECK(r.cohomology.h0_dim == 1);
    CHECK(r.cohomology.h1_free_rank == 1);
    CHECK(r.controls.locally_consistent);
    CHECK(r.controls.locally_inconsistent_edges.empty());
    CHECK(r.controls.local_global_agree);
    CHECK(r.controls.status == "PASS");
    CHECK(r.controls.identity_rank_agrees);

    // A single edge that is not even locally solvable: 2 (x_v - x_u) = 1.
    SheafSpec hard;
    hard.name = "synthetic-local-fail";
    hard.vertices = {{"u", 1}, {"v", 1}};
    hard.edges.push_back(make_edge("e", 0, 1, 1, scalar(2), scalar(2),
                                   EdgeConstraint::RequiredDiff, {1}));
    GateResult rh = evaluate(hard);
    CHECK(rh.status == "CONTRADICTION");
    CHECK(!rh.controls.locally_consistent);
    CHECK(rh.controls.locally_inconsistent_edges.size() == 1);
    if (rh.controls.locally_inconsistent_edges.size() == 1) {
        CHECK(rh.controls.locally_inconsistent_edges[0] == 0);
    }
    CHECK(rh.controls.local_global_agree);
}

void test_nodata() {
    // Missing restriction map.
    SheafSpec missing;
    missing.name = "missing-map";
    missing.vertices = {{"v0", 1}, {"v1", 1}};
    missing.edges.push_back(make_edge("e", 0, 1, 1, IntMatrix{}, IntMatrix{}));
    GateResult r1 = evaluate(missing);
    CHECK(r1.code == Code::NoData);
    CHECK(r1.status == "NODATA:missing-restriction-map");
    CHECK(!r1.pass());

    // Unknown stalk (dimension 0).
    SheafSpec unknown;
    unknown.name = "unknown-stalk";
    unknown.vertices = {{"v0", 0}};
    GateResult r2 = evaluate(unknown);
    CHECK(r2.code == Code::NoData);
    CHECK(r2.status == "NODATA:unknown-stalk:v0");

    // Empty graph.
    SheafSpec empty;
    empty.name = "empty";
    GateResult r3 = evaluate(empty);
    CHECK(r3.code == Code::NoData);
    CHECK(r3.status == "NODATA:empty-graph");

    // Missing rhs on a RequiredDiff edge.
    SheafSpec no_rhs;
    no_rhs.name = "missing-rhs";
    no_rhs.vertices = {{"v0", 1}, {"v1", 1}};
    no_rhs.edges.push_back(make_edge("e", 0, 1, 1, one(), one(), EdgeConstraint::RequiredDiff, {}));
    GateResult r4 = evaluate(no_rhs);
    CHECK(r4.code == Code::NoData);
    CHECK(r4.status == "NODATA:missing-rhs");

    // Size bound.
    SheafSpec big = path_spec();
    big.limits.max_vertices = 2;
    GateResult r5 = evaluate(big);
    CHECK(r5.code == Code::NoData);
    CHECK(r5.status == "NODATA:size-exceeded:vertices");

    // Entry magnitude bound (non-representable under the declared envelope).
    SheafSpec wide_entry = path_spec();
    wide_entry.edges[0].restrict_u = scalar(11);
    wide_entry.limits.max_entry_abs = 10;
    GateResult r6 = evaluate(wide_entry);
    CHECK(r6.code == Code::NoData);
    CHECK(r6.status == "NODATA:nonfinite");

    // C^0 total bound.
    SheafSpec c0 = path_spec();
    c0.limits.max_total_c0 = 1;
    GateResult r7 = evaluate(c0);
    CHECK(r7.code == Code::NoData);
    CHECK(r7.status == "NODATA:size-exceeded:c0");

    // Unknown vertex reference.
    SheafSpec unknown_vertex = path_spec();
    unknown_vertex.edges[0].v = 99;
    GateResult r8 = evaluate(unknown_vertex);
    CHECK(r8.code == Code::NoData);
    CHECK(r8.status == "NODATA:unknown-vertex");

    // Malformed: duplicate vertex id is a refusal, not a pass.
    SheafSpec duplicate = path_spec();
    duplicate.vertices[2].id = duplicate.vertices[1].id;
    GateResult r9 = evaluate(duplicate);
    CHECK(r9.code == Code::Red);
    CHECK(r9.status == "RED:invalid-spec:duplicate-vertex-id");
}

void test_tamper_and_forgery() {
    SheafSpec spec = triangle_inconsistent();
    GateResult r = evaluate(spec);
    CHECK(r.certificates.size() == 1);
    if (r.certificates.size() != 1) return;
    const Certificate cert = r.certificates[0];
    CHECK(verify_certificate(spec, cert).ok);

    // Tampering with the spec invalidates the binding.
    SheafSpec altered = spec;
    altered.edges[0].rhs[0] += 1;
    CertificateCheck tampered = verify_certificate(altered, cert);
    CHECK(!tampered.ok);
    CHECK(tampered.status == "RED:certificate-target-mismatch");

    // Zero functional: not a witness.
    Certificate zero = cert;
    std::fill(zero.lambda.begin(), zero.lambda.end(), 0);
    CHECK(verify_certificate(spec, zero).status == "RED:certificate-invalid");

    // Non-kernel functional.
    Certificate not_kernel = cert;
    not_kernel.lambda = {1, 0, 0};
    CHECK(verify_certificate(spec, not_kernel).status == "RED:certificate-invalid");

    // Kernel functional that does not separate rhs.
    Certificate no_separation = cert;
    no_separation.lambda = {0, 1, -1};
    CHECK(independent_rational_witness(spec, {1, 1, 1}));
    // (0,1,-1) is in the left kernel but pairs to 0 with (1,1,1).
    CHECK(verify_certificate(spec, no_separation).status == "RED:certificate-invalid");

    // Wrong digest.
    Certificate wrong_digest = cert;
    wrong_digest.target_digest = "00";
    CHECK(verify_certificate(spec, wrong_digest).status == "RED:certificate-target-mismatch");

    // Wrong lambda length.
    Certificate short_lambda = cert;
    short_lambda.lambda.resize(2);
    CHECK(verify_certificate(spec, short_lambda).status == "RED:certificate-invalid");

    // Still valid, unchanged.
    CHECK(verify_certificate(spec, cert).ok);

    // Modular forgery: 2 x_v = 1 with modulus 3 instead of 2.
    SheafSpec torsion;
    torsion.name = "synthetic-torsion";
    torsion.vertices = {{"v0", 1}, {"v1", 1}};
    torsion.edges.push_back(make_edge("e", 0, 1, 1, scalar(0), scalar(2),
                                      EdgeConstraint::RequiredDiff, {1}));
    GateResult rt = evaluate(torsion);
    CHECK(rt.certificates.size() == 1);
    if (rt.certificates.size() == 1) {
        Certificate mod = rt.certificates[0];
        CHECK(mod.kind == CertificateKind::Modular);
        CHECK(verify_certificate(torsion, mod).ok);
        Certificate wrong_modulus = mod;
        wrong_modulus.modulus = 3;
        CHECK(verify_certificate(torsion, wrong_modulus).status == "RED:certificate-invalid");
        Certificate bad_residue = mod;
        bad_residue.lambda = {2}; // residue must be < modulus
        CHECK(verify_certificate(torsion, bad_residue).status == "RED:certificate-invalid");
    }
}

void test_determinism_and_bounds() {
    SheafSpec spec = triangle_inconsistent();
    GateResult a = evaluate(spec);
    GateResult b = evaluate(spec);
    CHECK(a.receipt == b.receipt);
    CHECK(a.receipt_digest == b.receipt_digest);
    CHECK(a.spec_digest == b.spec_digest);

    SheafSpec renamed = spec;
    renamed.name = "another-name";
    CHECK(spec_digest(renamed) != spec_digest(spec));

    // Vertex relabeling preserves the cohomology invariants.
    SheafSpec relabeled;
    relabeled.name = "relabeled";
    relabeled.vertices = {{"c", 1}, {"b", 1}, {"a", 1}};
    relabeled.edges.push_back(make_edge("ab", 2, 1, 1, one(), one(),
                                        EdgeConstraint::RequiredDiff, {1}));
    relabeled.edges.push_back(make_edge("bc", 1, 0, 1, one(), one(),
                                        EdgeConstraint::RequiredDiff, {1}));
    relabeled.edges.push_back(make_edge("ca", 0, 2, 1, one(), one(),
                                        EdgeConstraint::RequiredDiff, {1}));
    GateResult rr = evaluate(relabeled);
    CHECK(rr.status == a.status);
    CHECK(rr.cohomology.h0_dim == a.cohomology.h0_dim);
    CHECK(rr.cohomology.h1_free_rank == a.cohomology.h1_free_rank);
    CHECK(rr.cohomology.delta0_rank == a.cohomology.delta0_rank);
    CHECK(rr.cohomology.inconsistent == a.cohomology.inconsistent);

    // Overflow guard in coboundary assembly: a self-loop whose two maximal
    // restrictions cancel in exact arithmetic (2^62 + 2^62) must be refused,
    // never wrapped around.
    SheafSpec overflow;
    overflow.name = "synthetic-overflow";
    overflow.vertices = {{"u", 1}};
    overflow.limits.max_entry_abs = (i64)1 << 62;
    overflow.edges.push_back(make_edge("loop", 0, 0, 1, scalar(-((i64)1 << 62)),
                                       scalar((i64)1 << 62)));
    GateResult ro = evaluate(overflow);
    CHECK(ro.code == Code::NoData);
    CHECK(ro.status == "NODATA:overflow");
}

void test_controls_identity_tarjan() {
    // Triangle plus an isolated vertex, all stalks of dimension 2.
    // H^0 = 2 * components = 4, H^1 = 2 * cycle-rank = 2.
    SheafSpec spec;
    spec.name = "synthetic-controls";
    spec.vertices = {{"v0", 2}, {"v1", 2}, {"v2", 2}, {"v3", 2}};
    spec.edges.push_back(make_edge("e01", 0, 1, 2, eye(2), eye(2)));
    spec.edges.push_back(make_edge("e12", 1, 2, 2, eye(2), eye(2)));
    spec.edges.push_back(make_edge("e20", 2, 0, 2, eye(2), eye(2)));
    GateResult r = evaluate(spec);
    CHECK(r.status == "PASS");
    CHECK(r.cohomology.h0_dim == 4);
    CHECK(r.cohomology.h1_free_rank == 2);
    CHECK(r.controls.identity_applicable);
    CHECK(r.controls.tarjan_components == 2);
    CHECK(r.controls.union_find_components == 2);
    CHECK(r.controls.components_agree);
    CHECK(r.controls.identity_expected_rank == 4);
    CHECK(r.controls.identity_expected_h0 == 4);
    CHECK(r.controls.identity_expected_h1 == 2);
    CHECK(r.controls.identity_snf_rank == 4);
    CHECK(r.controls.identity_snf_h0 == 4);
    CHECK(r.controls.identity_snf_h1 == 2);
    CHECK(r.controls.identity_rank_agrees);
    CHECK(r.controls.status == "PASS");

    // Parallel edges and a self-loop: cycle rank counts both.
    SheafSpec multi;
    multi.name = "synthetic-controls-multi";
    multi.vertices = {{"a", 2}, {"b", 2}};
    multi.edges.push_back(make_edge("e0", 0, 1, 2, eye(2), eye(2)));
    multi.edges.push_back(make_edge("e1", 0, 1, 2, eye(2), eye(2)));
    multi.edges.push_back(make_edge("loop", 0, 0, 2, eye(2), eye(2)));
    GateResult rm = evaluate(multi);
    CHECK(rm.status == "PASS");
    CHECK(rm.cohomology.h0_dim == 2);
    CHECK(rm.cohomology.h1_free_rank == 4);
    CHECK(rm.controls.identity_expected_rank == 2);
    CHECK(rm.controls.identity_expected_h1 == 4);
    CHECK(rm.controls.identity_rank_agrees);
    CHECK(rm.controls.components_agree);

    // Identity control is typed NODATA when the stalks are not matched.
    SheafSpec mixed;
    mixed.name = "synthetic-controls-mixed";
    mixed.vertices = {{"u", 1}, {"v", 2}};
    mixed.edges.push_back(make_edge("e", 0, 1, 1, mat(1, 1, {1}), mat(1, 2, {1, 0})));
    GateResult rx = evaluate(mixed);
    CHECK(rx.status == "PASS"); // the gate itself is still solvable
    CHECK(!rx.controls.identity_applicable);
    CHECK(rx.controls.identity_status == "NODATA:control-identity-not-applicable");
    CHECK(rx.controls.status == "NODATA:control-identity-not-applicable");
    CHECK(rx.controls.components_agree);
}

void test_no_fabricated_pass() {
    std::vector<std::pair<std::string, SheafSpec>> cases;

    SheafSpec missing;
    missing.name = "missing";
    missing.vertices = {{"v0", 1}, {"v1", 1}};
    missing.edges.push_back(make_edge("e", 0, 1, 1, IntMatrix{}, IntMatrix{}));
    cases.push_back({"missing-map", missing});

    SheafSpec empty;
    empty.name = "empty";
    cases.push_back({"empty", empty});

    cases.push_back({"inconsistent", triangle_inconsistent()});

    SheafSpec oversized = path_spec();
    oversized.limits.max_edges = 1;
    cases.push_back({"oversized", oversized});

    SheafSpec malformed = path_spec();
    malformed.edges[1].restrict_v = mat(2, 2, {1, 0, 0, 1});
    cases.push_back({"malformed", malformed});

    for (const auto & item : cases) {
        GateResult r = evaluate(item.second);
        CHECK_MSG(!r.pass(), item.first + " must not pass");
        CHECK_MSG(r.status != "PASS", item.first + " must not report PASS");
        CHECK_MSG(r.code != Code::Pass, item.first + " code must not be Pass");
        bool typed = r.status == "CONTRADICTION" ||
                     r.status.compare(0, 7, "NODATA:") == 0 ||
                     r.status.compare(0, 4, "RED:") == 0;
        CHECK_MSG(typed, item.first + " status must be typed");
        // A receipt is always emitted, including for refusals.
        CHECK(!r.receipt.empty());
        CHECK(r.receipt_digest == sha256_hex(r.receipt));
    }
}

} // namespace

int main() {
    test_consistent_global_section();
    test_planted_inconsistent_cycle();
    test_torsion_obstruction();
    test_locally_ok_globally_inconsistent();
    test_nodata();
    test_tamper_and_forgery();
    test_determinism_and_bounds();
    test_controls_identity_tarjan();
    test_no_fabricated_pass();

    std::printf("sheaf_evidence tests: %d passed, %d failed\n", g_tr.passed, g_tr.failed);
    return g_tr.failed == 0 ? 0 : 1;
}
