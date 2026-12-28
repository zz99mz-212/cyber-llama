#pragma once

// -----------------------------------------------------------------------------
// Exact discrete sheaf-cohomology evidence-consistency gate (cyber-llama, R153).
//
// Clean-room C++17 prototype. Classical CPU integer arithmetic only: no
// floating point, no model call, no network, no wall clock, no threads, no KV
// or steering mutation. Self-contained: it includes no llama/ggml header and
// depends only on the C++ standard library.
//
// Model: a cellular sheaf over a finite graph.
//   * A vertex v has a stalk F(v) = Z^{d_v} (finite rank, integer sections).
//   * An edge e = (u, v) has a stalk F(e) = Z^{d_e} and integer restriction
//     (overlap) maps R_{u->e}: F(u) -> F(e), R_{v->e}: F(v) -> F(e).
//   * C^0 = (+)_v F(v), C^1 = (+)_e F(e), and the coboundary is the block matrix
//         (delta^0 x)_e = R_{v->e} x_v - R_{u->e} x_u.
//     A typed edge constraint may instead demand an affine value (RequiredDiff):
//         R_{v->e} x_v - R_{u->e} x_u = rhs_e.
//     A self-loop (u == v) is allowed and contributes (R_v - R_u) x_v.
//
// Exact cohomology (all over Z, via Smith normal form of delta^0):
//   H^0 = ker delta^0                              (global sections)
//   H^1 = coker delta^0 = Z^{n1-r} (+) (+)_i Z/d_i  (obstruction group)
// with r = rank(delta^0) and d_i the invariant factors > 0. A target rhs is
// consistent iff rhs is in the image of delta^0 over Z; otherwise the gate
// reports CONTRADICTION together with a dual certificate.
//
// Dual certificate, verifiable without redoing the SNF:
//   * Rational : lambda in Z^{n1} with lambda^T delta^0 = 0 and lambda^T rhs != 0.
//   * Modular  : a modulus q >= 2 and lambda in Z_q^{n1} with
//                lambda^T delta^0 = 0 (mod q) and lambda^T rhs != 0 (mod q).
//                q need not be prime: for a torsion obstruction the modulus is
//                the invariant factor itself (for example delta^0 = [4],
//                rhs = [2]: q = 4, lambda = 1, so 4 = 0 and 2 != 0 mod 4).
//                If rhs were A x, every such lambda would give lambda^T rhs = 0,
//                so the certificate is a complete proof of non-membership.
// Verification is a separate entry point: it rebuilds delta^0 and rhs from the
// spec, re-checks the digest binding and the certificate identities.
//
// Fail-closed law: PASS requires a solved, verified system. Everything else is
//   CONTRADICTION  a solved system whose rhs is not in the image (certificate attached)
//   NODATA:<why>   absence: no evidence, unknown stalk/vertex, missing map or rhs,
//                  size bound, non-representable magnitude, overflow, iteration cap
//   RED:<why>      refusal: malformed spec, tampered or forged certificate,
//                  internal control mismatch
// Absence is never a zero and never a pass.
//
// Matched controls: the identity-map constant sheaf (where H^0 = d*components
// and H^1 = d*cycle-rank) is cross-checked against an independent Tarjan SCC /
// spanning-forest count, plus a local-consistency control (per-edge solvability
// versus the global verdict).
//
// Classical discrete mathematics only. No quantum, plasma, physical-spacetime,
// consciousness or model-accuracy claim is made.
// -----------------------------------------------------------------------------

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace cyber_llama {
namespace sheaf {

inline constexpr uint32_t kSheafEvidenceVersion = 1;

// FIPS 180-4 SHA-256, lowercase hex. Deterministic, self-contained.
std::string sha256_hex(std::string_view data);

using i64 = int64_t;

// -----------------------------------------------------------------------------
// 1. Integer matrices
// -----------------------------------------------------------------------------

// Row-major dense integer matrix. `values.size()` must be `rows * cols`.
struct IntMatrix {
    uint32_t         rows   = 0;
    uint32_t         cols   = 0;
    std::vector<i64> values;

    // Defensive read: returns 0 outside the matrix instead of reading OOB.
    // Callers validate shapes before solving, so this never masks bad input.
    i64 at(uint32_t r, uint32_t c) const noexcept;
};

IntMatrix identity_matrix(uint32_t dim);
IntMatrix zero_matrix(uint32_t rows, uint32_t cols);

// -----------------------------------------------------------------------------
// 2. Graph, stalks and typed edge constraints
// -----------------------------------------------------------------------------

enum class EdgeConstraint : uint8_t {
    Equal        = 0, // R_v x_v - R_u x_u = 0     (ordinary restriction equality)
    RequiredDiff = 1, // R_v x_v - R_u x_u = rhs   (affine typed evidence requirement)
};
const char * edge_constraint_name(EdgeConstraint constraint) noexcept;

// A vertex and its stalk F(v) = Z^{dim}.
struct Stalk {
    std::string id;
    uint32_t    dim = 0;
};

// An edge e = (u, v) with its stalk F(e) = Z^{dim} and the two overlap
// restriction maps (rows = edge dim, cols = the endpoint stalk dim).
struct Edge {
    std::string    id;
    uint32_t       u   = 0;
    uint32_t       v   = 0;
    uint32_t       dim = 0;
    IntMatrix      restrict_u;
    IntMatrix      restrict_v;
    EdgeConstraint constraint = EdgeConstraint::Equal;
    std::vector<i64> rhs; // RequiredDiff: size dim. Equal: empty or all zero, size dim.
};

// Hard bounds. Everything is bounded so the prototype always terminates.
struct Limits {
    uint32_t max_vertices   = 64;
    uint32_t max_edges      = 256;
    uint32_t max_vertex_dim = 8;
    uint32_t max_edge_dim   = 8;
    uint32_t max_total_c0   = 128; // total vertices stalk dimension
    uint32_t max_total_c1   = 256; // total edges stalk dimension
    i64      max_entry_abs  = 1000000000LL; // input coefficient magnitude
};

struct SheafSpec {
    std::string        name;
    std::vector<Stalk> vertices;
    std::vector<Edge>  edges;
    Limits             limits;
};

// Typed outcome of the gate. `status` is the canonical token:
//   "PASS", "CONTRADICTION", "NODATA:<reason>", "RED:<reason>".
enum class Code : int32_t {
    Pass          = 0,
    Contradiction = 1,
    NoData        = 2,
    Red           = 3,
};
const char * code_name(Code code) noexcept;

struct Validation {
    Code        code   = Code::Pass;
    std::string status = "PASS";
    bool ok() const noexcept { return code == Code::Pass; }
};

// Fully validates ids, shapes, bounds, entry magnitudes and constraint
// consistency. Missing data is NODATA; malformed data is RED.
Validation validate(const SheafSpec & spec);

// -----------------------------------------------------------------------------
// 3. Coboundary and cohomology
// -----------------------------------------------------------------------------

// delta^0 (n1 x n0) and rhs (n1), plus the offsets used to slice C^0/C^1.
struct Coboundary {
    IntMatrix             delta0;
    std::vector<i64>      rhs;
    std::vector<uint32_t> vertex_offset; // size vertices + 1
    std::vector<uint32_t> edge_offset;   // size edges + 1
};

// Returns false with a typed `status` on validation failure or overflow.
bool build_coboundary(const SheafSpec & spec, Coboundary & out, std::string & status);

struct Cohomology {
    uint32_t         c0_dim       = 0; // n0
    uint32_t         c1_dim       = 0; // n1
    uint32_t         delta0_rank  = 0; // r
    uint32_t         h0_dim       = 0; // n0 - r
    uint32_t         h1_free_rank = 0; // n1 - r
    std::vector<i64> torsion_invariants; // invariant factors > 1, ascending
    uint32_t         components   = 0; // connected components of the underlying graph
    bool             inconsistent = false;  // rhs not in im delta^0 over Z
    bool             b_in_saturation = false; // rhs in im over Q but not over Z
    bool             has_global_section = false;
    std::vector<i64> global_section; // C^0 coordinates, vertex_offset order
};

// -----------------------------------------------------------------------------
// 4. Certificates
// -----------------------------------------------------------------------------

enum class CertificateKind : uint8_t {
    Rational = 0,
    Modular  = 1,
};
const char * certificate_kind_name(CertificateKind kind) noexcept;

struct Certificate {
    CertificateKind  kind = CertificateKind::Rational;
    i64              modulus = 0;   // Modular only; q >= 2, not necessarily prime
    std::vector<i64> lambda;         // Rational: integer functional over C^1
                                    // Modular: residues in [0, modulus)
    bool             torsion = false; // witnesses a torsion obstruction
    std::string      target_digest;   // binds the exact SheafSpec
};

struct CertificateCheck {
    bool        ok = false;
    std::string status = "NODATA:not-checked";
    std::string detail;
};

// Independent replay: rebuilds delta^0 and rhs from the spec, checks the
// digest binding, then checks the certificate identities. Does not redo the SNF.
CertificateCheck verify_certificate(const SheafSpec & spec, const Certificate & certificate);

// Independent replay of a claimed global section: A x == rhs exactly.
CertificateCheck verify_global_section(const SheafSpec & spec,
                                       const std::vector<i64> & section);

// -----------------------------------------------------------------------------
// 5. Controls
// -----------------------------------------------------------------------------

struct ControlReport {
    bool        identity_applicable = false;
    std::string identity_status = "NODATA:control-identity-not-applicable";
    uint32_t    tarjan_components = 0;
    uint32_t    union_find_components = 0;
    bool        components_agree = false;
    uint32_t    identity_expected_rank = 0;
    uint32_t    identity_expected_h0 = 0;
    uint32_t    identity_expected_h1 = 0;
    uint32_t    identity_snf_rank = 0;
    uint32_t    identity_snf_h0 = 0;
    uint32_t    identity_snf_h1 = 0;
    bool        identity_rank_agrees = false;
    bool        locally_consistent = false;
    std::vector<uint32_t> locally_inconsistent_edges;
    bool        local_global_agree = false;
    std::string status = "NODATA:not-run";
};

// Runs the matched identity-map / Tarjan / local-consistency controls against
// an already computed cohomology. Exposed for tests; evaluate() runs it too.
ControlReport run_controls(const SheafSpec & spec, const Cohomology & cohomology);

// -----------------------------------------------------------------------------
// 6. Gate
// -----------------------------------------------------------------------------

struct GateResult {
    Code                     code = Code::NoData;
    std::string              status = "NODATA:uninitialized";
    Cohomology               cohomology;
    std::vector<Certificate> certificates;
    ControlReport            controls;
    std::string              spec_digest;
    std::string              receipt;        // canonical text
    std::string              receipt_digest; // SHA-256 of receipt
    bool pass() const noexcept { return code == Code::Pass; }
};

// Canonical digest of the whole spec (ids, dims, maps, constraints, rhs, limits).
std::string spec_digest(const SheafSpec & spec);

// Canonical receipt text (deterministic field order, length-prefixed values).
std::string canonical_receipt(const GateResult & result);

// The gate: validate -> build -> SNF -> cohomology -> certificates -> controls.
GateResult evaluate(const SheafSpec & spec);

// Splits a flat C^0 section into per-vertex integer sections.
std::vector<std::vector<i64>> split_section(const SheafSpec & spec,
                                           const std::vector<i64> & section);

} // namespace sheaf
} // namespace cyber_llama
