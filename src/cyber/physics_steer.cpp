// SPDX-License-Identifier: MIT
// Provenance-Declaration: cyber-llama fork addition (commit 128a487c7, module physics_steer; rights MIT-llama-fork; base LICENSE MIT, NOTICE.cyber.md).
// Origin: original-invention.
// Clean-room: authored for cyber-llama from published algorithms, standard mathematics, public specifications and concept-level design notes; no third-party or sibling-repository code copied (NOTICE.cyber.md section 2).
// Provenance note: author declaration observed on disk; not an independent legal attestation.
#include "cyber_llama/physics_steer.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>

namespace cyber_llama::steer {

namespace {

constexpr double kPi = 3.14159265358979323846;

bool all_finite(const float * data, size_t count) noexcept {
    for (size_t i = 0; i < count; ++i) {
        if (!std::isfinite(data[i])) {
            return false;
        }
    }
    return true;
}

bool all_finite(const physics::Ghrr4x4 & m) noexcept {
    return all_finite(m.re, 16) && all_finite(m.im, 16);
}

double vec_norm(const std::vector<float> & v) noexcept {
    double sum = 0.0;
    for (const float x : v) {
        const double d = static_cast<double>(x);
        sum += d * d;
    }
    return std::sqrt(sum);
}

// Packed Wilson 4x4 layout: 16 real floats followed by 16 imaginary floats.
void pack_ghrr(const physics::Ghrr4x4 & m, float out[32]) noexcept {
    std::memcpy(out,      m.re, 16 * sizeof(float));
    std::memcpy(out + 16, m.im, 16 * sizeof(float));
}

uint64_t splitmix64(uint64_t x) noexcept {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

double unit_from(uint64_t h) noexcept {
    // 53 high bits -> [0, 1) exactly representable in double.
    return static_cast<double>(h >> 11) * (1.0 / 9007199254740992.0);
}

int severity_rank(Status s) noexcept {
    switch (s) {
        case Status::Ok:              return 0;
        case Status::NoDataUncertain: return 1;
        case Status::RedInconsistent: return 2;
        case Status::Tampered:        return 3;
        case Status::ShapeMismatch:   return 4;
        case Status::NonFinite:       return 5;
        case Status::KernelError:     return 6;
        case Status::InvalidArgument: return 7;
    }
    return 7;
}

Status worst(Status a, Status b) noexcept {
    return severity_rank(a) >= severity_rank(b) ? a : b;
}

Status map_kernel_rc(int32_t rc) noexcept {
    switch (rc) {
        case 0:  return Status::Ok;
        case -1: return Status::InvalidArgument;
        case -2: return Status::InvalidArgument;
        case -3: return Status::NonFinite;
        case -4: return Status::KernelError;
        default: return Status::KernelError;
    }
}

} // namespace

const char * status_name(Status s) noexcept {
    switch (s) {
        case Status::Ok:              return "ok";
        case Status::InvalidArgument: return "invalid-argument";
        case Status::NonFinite:       return "non-finite";
        case Status::ShapeMismatch:   return "shape-mismatch";
        case Status::RedInconsistent: return "inconsistent";
        case Status::NoDataUncertain: return "uncertain";
        case Status::Tampered:        return "tampered";
        case Status::KernelError:     return "kernel-error";
    }
    return "unknown";
}

const char * status_tag(Status s) noexcept {
    switch (s) {
        case Status::Ok:              return "OK";
        case Status::InvalidArgument: return "ERR:invalid-argument";
        case Status::NonFinite:       return "ERR:non-finite";
        case Status::ShapeMismatch:   return "ERR:shape-mismatch";
        case Status::RedInconsistent: return "RED:inconsistent";
        case Status::NoDataUncertain: return "NODATA:uncertain";
        case Status::Tampered:        return "RED:tampered";
        case Status::KernelError:     return "ERR:kernel";
    }
    return "ERR:unknown";
}

// ---------------------------------------------------------------------------
// 1. Syntergic field steering
// ---------------------------------------------------------------------------
Status relax_steering_vector(
        std::vector<float>       & phi,
        const std::vector<float> & source,
        const RelaxConfig        & cfg,
        RelaxReport              * out) {
    if (out != nullptr) {
        *out = RelaxReport{};
    }
    if (cfg.rows == 0u || cfg.cols == 0u || !std::isfinite(cfg.coupling) ||
        !std::isfinite(cfg.step) || cfg.coupling < 0.0f || cfg.step <= 0.0f ||
        !std::isfinite(cfg.max_norm_ratio)) {
        return Status::InvalidArgument;
    }
    const size_t total = static_cast<size_t>(cfg.rows) * static_cast<size_t>(cfg.cols);
    if (phi.size() != total || source.size() != total) {
        return Status::ShapeMismatch;
    }
    if (!all_finite(phi.data(), total) || !all_finite(source.data(), total)) {
        return Status::NonFinite;
    }

    std::vector<float> work(phi);
    physics::SyntergicResult res{};
    const int32_t rc = physics::relax_syntergic_field(
            work.data(), source.data(), cfg.rows, cfg.cols,
            cfg.coupling, cfg.step, cfg.max_iters, &res, false);
    if (rc != 0) {
        return map_kernel_rc(rc);
    }

    if (!std::isfinite(res.energy_before) || !std::isfinite(res.energy_after) ||
        !std::isfinite(res.final_grad_norm) || !std::isfinite(res.contraction_rho)) {
        return Status::NonFinite;
    }
    if (!all_finite(work.data(), total)) {
        return Status::NonFinite;
    }

    RelaxReport rep{};
    rep.status            = Status::Ok;
    rep.energy_before     = res.energy_before;
    rep.energy_after      = res.energy_after;
    rep.final_grad_norm   = res.final_grad_norm;
    rep.contraction_rho   = res.contraction_rho;
    rep.iters_run         = res.iters_run;
    rep.norm_before       = vec_norm(phi);
    rep.norm_after        = vec_norm(work);
    rep.contracting       = (res.iters_run == 0u) || (res.contraction_rho < 1.0);

    const double energy_tol = 1e-6 * std::max(1.0, std::abs(res.energy_before));
    rep.energy_non_increasing = res.energy_after <= res.energy_before + energy_tol;

    const double ratio   = std::clamp(cfg.max_norm_ratio, 1.0, 4.0);
    const double ref     = std::max({rep.norm_before, vec_norm(source), 1e-12});
    rep.norm_bounded     = rep.norm_after <= ratio * ref + 1e-6;

    if (!rep.energy_non_increasing || !rep.norm_bounded) {
        rep.status = Status::RedInconsistent;
    }
    if (out != nullptr) {
        *out = rep;
    }
    if (rep.status != Status::Ok) {
        return rep.status;
    }
    phi = std::move(work);
    return Status::Ok;
}

// ---------------------------------------------------------------------------
// 2. Wilson plaquette / contradiction gate
// ---------------------------------------------------------------------------
Status gate_plaquette_loop(
        const physics::Ghrr4x4 & claim_ab,
        const physics::Ghrr4x4 & evidence_bc,
        const physics::Ghrr4x4 & claim_cd,
        const physics::Ghrr4x4 & evidence_da,
        double                   max_defect,
        PlaquetteVerdict       * out) {
    if (out != nullptr) {
        *out = PlaquetteVerdict{};
    }
    if (!std::isfinite(max_defect) || max_defect < 0.0 || max_defect > 2.0) {
        return Status::InvalidArgument;
    }
    const physics::Ghrr4x4 * links[4] = {&claim_ab, &evidence_bc, &claim_cd, &evidence_da};
    for (const physics::Ghrr4x4 * link : links) {
        if (!all_finite(*link)) {
            return Status::NonFinite;
        }
    }

    float packed[4][32];
    for (int i = 0; i < 4; ++i) {
        pack_ghrr(*links[i], packed[i]);
    }

    double trace  = 0.0;
    double defect = 0.0;
    const int32_t rc = physics::wilson_plaquette_score(
            packed[0], packed[1], packed[2], packed[3], 32, &trace, &defect, false);
    if (rc != 0) {
        return map_kernel_rc(rc);
    }
    if (!std::isfinite(trace) || !std::isfinite(defect)) {
        return Status::NonFinite;
    }

    PlaquetteVerdict verdict{};
    verdict.holonomy_trace       = trace;
    verdict.contradiction_defect = defect;
    verdict.consistent           = defect <= max_defect;
    verdict.status               = verdict.consistent ? Status::Ok : Status::RedInconsistent;
    if (out != nullptr) {
        *out = verdict;
    }
    return verdict.status;
}

// ---------------------------------------------------------------------------
// 3. Spectral uncertainty guard
// ---------------------------------------------------------------------------
Status guard_spectral_basin(
        const std::vector<float> & samples,
        double                     min_flatness,
        double                     max_flatness,
        SpectralGuard            * out) {
    if (out != nullptr) {
        *out = SpectralGuard{};
    }
    if (!std::isfinite(min_flatness) || !std::isfinite(max_flatness) ||
        min_flatness < 0.0 || max_flatness > 1.0 || min_flatness > max_flatness) {
        return Status::InvalidArgument;
    }
    const size_t n = samples.size();
    if (n < 2u || (n & (n - 1u)) != 0u ||
        n > static_cast<size_t>(std::numeric_limits<uint32_t>::max())) {
        return Status::InvalidArgument;
    }
    if (!all_finite(samples.data(), n)) {
        return Status::NonFinite;
    }

    double flatness = 0.0;
    const int32_t rc = physics::wiener_spectral_flatness(
            samples.data(), static_cast<uint32_t>(n), &flatness, false);
    if (rc != 0) {
        return map_kernel_rc(rc);
    }
    if (!std::isfinite(flatness)) {
        return Status::NonFinite;
    }

    double energy = 0.0;
    for (const float x : samples) {
        const double d = static_cast<double>(x);
        energy += d * d;
    }
    double entropy = 0.0;
    if (energy > 0.0 && std::isfinite(energy)) {
        for (const float x : samples) {
            const double d = static_cast<double>(x);
            const double p = (d * d) / energy;
            if (p > 0.0) {
                entropy -= p * std::log2(p);
            }
        }
    }
    const double max_entropy = std::log2(static_cast<double>(n));

    SpectralGuard guard{};
    guard.flatness         = std::clamp(flatness, 0.0, 1.0);
    guard.entropy_bits     = entropy;
    guard.max_entropy_bits = max_entropy;
    guard.normalized_entropy = (max_entropy > 0.0) ? entropy / max_entropy : 0.0;
    guard.collapsed        = guard.flatness < min_flatness;
    guard.noise_like       = guard.flatness > max_flatness;
    guard.accepted         = !guard.collapsed && !guard.noise_like;
    guard.status           = guard.accepted ? Status::Ok : Status::NoDataUncertain;

    if (out != nullptr) {
        *out = guard;
    }
    return guard.status;
}

// ---------------------------------------------------------------------------
// 4. GHRR evidence binding
// ---------------------------------------------------------------------------
physics::Ghrr4x4 evidence_key(uint64_t provenance) noexcept {
    float angles[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const uint64_t base = splitmix64(provenance ^ 0xA0761D6478BD642FULL);
    for (int k = 0; k < 4; ++k) {
        const uint64_t h = splitmix64(base + static_cast<uint64_t>(k) * 0xD1B54A32D192ED03ULL);
        angles[k] = static_cast<float>((unit_from(h) * 2.0 - 1.0) * kPi);
    }
    const float mix = static_cast<float>(0.55 + 0.40 * unit_from(splitmix64(base)));
    return physics::ghrr_from_angles(angles, mix);
}

Status bind_evidence(
        uint64_t                provenance,
        const physics::Ghrr4x4 & value,
        EvidenceRecord         * out) {
    if (out == nullptr) {
        return Status::InvalidArgument;
    }
    *out = EvidenceRecord{};
    if (!all_finite(value)) {
        return Status::NonFinite;
    }
    const physics::Ghrr4x4 key = evidence_key(provenance);
    const physics::Ghrr4x4 bound = physics::ghrr_bind(value, key, false);
    if (!all_finite(bound)) {
        return Status::NonFinite;
    }
    out->provenance = provenance;
    out->key        = key;
    out->bound      = bound;
    return Status::Ok;
}

Status unbind_evidence(
        const EvidenceRecord & rec,
        physics::Ghrr4x4     * out_value,
        double                 max_residual) {
    if (out_value == nullptr || !std::isfinite(max_residual) || max_residual < 0.0) {
        return Status::InvalidArgument;
    }
    if (!all_finite(rec.key) || !all_finite(rec.bound)) {
        return Status::NonFinite;
    }
    const physics::Ghrr4x4 expected_key = evidence_key(rec.provenance);
    if (physics::ghrr_frobenius_diff(rec.key, expected_key) > max_residual) {
        return Status::Tampered;
    }
    const physics::Ghrr4x4 value = physics::ghrr_unbind(rec.bound, rec.key, false);
    if (!all_finite(value)) {
        return Status::NonFinite;
    }
    *out_value = value;
    return Status::Ok;
}

Status verify_evidence(
        const EvidenceRecord  & rec,
        const physics::Ghrr4x4 & expected,
        double                  max_residual,
        double                * out_residual) {
    if (out_residual != nullptr) {
        *out_residual = std::numeric_limits<double>::infinity();
    }
    if (!all_finite(expected)) {
        return Status::NonFinite;
    }
    physics::Ghrr4x4 recovered{};
    const Status rc = unbind_evidence(rec, &recovered, max_residual);
    if (rc != Status::Ok) {
        return rc;
    }
    const double residual = physics::ghrr_frobenius_diff(recovered, expected);
    if (!std::isfinite(residual)) {
        return Status::NonFinite;
    }
    if (out_residual != nullptr) {
        *out_residual = residual;
    }
    return residual <= max_residual ? Status::Ok : Status::Tampered;
}

// ---------------------------------------------------------------------------
// 5. Composite steering plan
// ---------------------------------------------------------------------------
Status evaluate_steering_plan(
        SteeringPlan     & plan,
        const PlanConfig & cfg,
        PlanReport       * out) {
    PlanReport rep{};
    rep.status = Status::Ok;

    if (plan.check_record) {
        double residual = std::numeric_limits<double>::infinity();
        const Status s = verify_evidence(plan.record, plan.expected, cfg.bind_residual, &residual);
        rep.evidence_status = s;
        rep.bind_residual   = residual;
        rep.status          = worst(rep.status, s);
    } else {
        rep.evidence_status = Status::Ok;
        rep.bind_residual   = 0.0;
    }

    {
        PlaquetteVerdict verdict{};
        const Status s = gate_plaquette_loop(
                plan.claim_ab, plan.evidence_bc, plan.claim_cd, plan.evidence_da,
                cfg.max_defect, &verdict);
        verdict.status = s;
        rep.plaquette  = verdict;
        rep.status     = worst(rep.status, s);
    }

    {
        SpectralGuard guard{};
        const Status s = guard_spectral_basin(
                plan.spectral, cfg.min_flatness, cfg.max_flatness, &guard);
        guard.status = s;
        rep.spectral = guard;
        rep.status   = worst(rep.status, s);
    }

    {
        RelaxReport relax{};
        const Status s = relax_steering_vector(plan.steering, plan.evidence, plan.relax, &relax);
        relax.status = s;
        rep.relax    = relax;
        rep.status   = worst(rep.status, s);
    }

    if (out != nullptr) {
        *out = rep;
    }
    return rep.status;
}

} // namespace cyber_llama::steer
