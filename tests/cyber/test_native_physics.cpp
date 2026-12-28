// SPDX-License-Identifier: MIT
// Provenance-Declaration: cyber-llama fork addition (commit 128a487c7, module native_physics; rights MIT-llama-fork; base LICENSE MIT, NOTICE.cyber.md).
// Origin: original-invention.
// Clean-room: authored for cyber-llama from published algorithms, standard mathematics, public specifications and concept-level design notes; no third-party or sibling-repository code copied (NOTICE.cyber.md section 2).
// Provenance note: author declaration observed on disk; not an independent legal attestation.
// Standalone C++17 unit test for native_physics classical CPU kernels:
// syntergic relaxation, GHRR 4x4 complex binding, Wilson plaquette holonomy,
// radix-2 FFT / Wiener spectral flatness, SIMD/scalar parity and dispatch
// telemetry. Synthetic fixtures only; no quantum speedup is claimed.
#include "cyber_llama/native_physics.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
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

using namespace cyber_llama::physics;

struct XorShift64 {
    uint64_t state;
    explicit XorShift64(uint64_t seed) : state(seed ? seed : 0x9e3779b97f4a7c15ULL) {}
    uint64_t next_u64() {
        uint64_t x = state;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        state = x;
        return x;
    }
    double next_signed() {
        return (static_cast<double>(next_u64() >> 11) * (1.0 / 9007199254740992.0)) * 2.0 - 1.0;
    }
};

void pack_ghrr_32(const Ghrr4x4 & m, float out[32]) {
    std::memcpy(out, m.re, 16 * sizeof(float));
    std::memcpy(out + 16, m.im, 16 * sizeof(float));
}

void test_dispatch_telemetry() {
    reset_dispatch_stats();
    DispatchStats st = dispatch_stats();
    CHECK(st.avx2_calls == 0u);
    CHECK(st.scalar_calls == 0u);
    const bool has_avx2 = st.cpu_has_avx2_fma;

    const float angles[4] = {0.2f, 0.7f, 1.3f, -0.4f};
    const Ghrr4x4 a = ghrr_from_angles(angles, 0.8f);
    const Ghrr4x4 id = ghrr_identity();
    (void) ghrr_bind(a, id, /*force_scalar=*/true);
    st = dispatch_stats();
    CHECK(st.scalar_calls == 1u);
    CHECK(st.avx2_calls == 0u);

    (void) ghrr_bind(a, id, /*force_scalar=*/false);
    st = dispatch_stats();
    if (has_avx2) {
        CHECK(st.avx2_calls == 1u);
        CHECK(st.scalar_calls == 1u);
    } else {
        CHECK(st.avx2_calls == 0u);
        CHECK(st.scalar_calls == 2u);
    }

    reset_dispatch_stats();
    st = dispatch_stats();
    CHECK(st.avx2_calls == 0u);
    CHECK(st.scalar_calls == 0u);
    CHECK(st.cpu_has_avx2_fma == has_avx2);
}

void test_ghrr_algebra() {
    const Ghrr4x4 id = ghrr_identity();
    for (int i = 0; i < 16; ++i) {
        CHECK(id.re[i] == ((i % 5 == 0) ? 1.0f : 0.0f));
        CHECK(id.im[i] == 0.0f);
    }
    const Ghrr4x4 id_d = ghrr_dagger(id);
    CHECK(ghrr_frobenius_diff(id, id_d) <= 1e-7);

    const float aa[4] = {0.2f, 0.7f, 1.3f, -0.4f};
    const float ab[4] = {1.1f, -0.6f, 0.3f, 0.9f};
    const Ghrr4x4 a = ghrr_from_angles(aa, 0.85f);
    const Ghrr4x4 b = ghrr_from_angles(ab, 0.75f);

    // Unitarity: A^dagger * A == I and A * A^dagger == I.
    CHECK(ghrr_frobenius_diff(ghrr_bind(ghrr_dagger(a), a, true), id) < 1e-4);
    CHECK(ghrr_frobenius_diff(ghrr_bind(a, ghrr_dagger(a), true), id) < 1e-4);
    // Dagger is an involution.
    CHECK(ghrr_frobenius_diff(ghrr_dagger(ghrr_dagger(a)), a) < 1e-7);

    const Ghrr4x4 ab_s = ghrr_bind(a, b, true);
    const Ghrr4x4 ba_s = ghrr_bind(b, a, true);
    CHECK_MSG(ghrr_frobenius_diff(ab_s, ba_s) > 1e-3,
              "non-diagonal GHRR bind must be non-commutative");

    // Exact unbinding: (A*B) * B^dagger == A.
    const Ghrr4x4 rec = ghrr_unbind(ab_s, b, true);
    CHECK(ghrr_frobenius_diff(rec, a) < 1e-4);

    // AVX2 vs scalar parity (if host lacks AVX2 both use scalar).
    const Ghrr4x4 ab_f = ghrr_bind(a, b, false);
    const Ghrr4x4 rec_f = ghrr_unbind(ab_f, b, false);
    CHECK(ghrr_frobenius_diff(ab_s, ab_f) <= 1e-5);
    CHECK(ghrr_frobenius_diff(rec_f, a) < 1e-4);
    CHECK(ghrr_frobenius_diff(rec_f, rec) <= 1e-5);

    // Null-angle constructor falls back to identity.
    const Ghrr4x4 null_m = ghrr_from_angles(nullptr, 0.5f);
    CHECK(ghrr_frobenius_diff(null_m, id) <= 1e-7);
    // Frobenius diff of a matrix with itself is zero.
    CHECK(ghrr_frobenius_diff(a, a) == 0.0);
}

void test_wilson_plaquette() {
    // SU(2) quaternion mode (n_edges == 4): (w, x, y, z).
    const float q_id[4]   = { 1.0f, 0.0f, 0.0f, 0.0f};
    const float q_flip[4] = {-1.0f, 0.0f, 0.0f, 0.0f};
    double tr = 0.0, def = 0.0;

    CHECK(wilson_plaquette_score(q_id, q_id, q_id, q_id, 4, &tr, &def, true) == 0);
    CHECK(std::fabs(tr - 1.0) < 1e-6);
    CHECK(def < 1e-5);

    CHECK(wilson_plaquette_score(q_id, q_id, q_id, q_flip, 4, &tr, &def, false) == 0);
    CHECK(std::fabs(tr + 1.0) < 1e-6);
    CHECK(def > 1.5 && def <= 2.0 + 1e-6);

    double tr_s = 0.0, def_s = 0.0;
    CHECK(wilson_plaquette_score(q_id, q_id, q_id, q_flip, 4, &tr_s, &def_s, true) == 0);
    CHECK(std::fabs(tr - tr_s) <= 1e-5);
    CHECK(std::fabs(def - def_s) <= 1e-5);

    // Non-trivial SU(2) unit quaternion (normalized internally).
    const float q_a[4] = {0.5f, 0.5f, 0.5f, 0.5f};
    CHECK(wilson_plaquette_score(q_a, q_a, q_a, q_a, 4, &tr, &def, false) == 0);
    CHECK(def >= 0.0 && def <= 2.0 + 1e-5);

    // Multiple quaternion plaquettes (n_edges=12 -> 3 plaquettes).
    std::vector<float> m1(12, 0.0f), m2(12, 0.0f), m3(12, 0.0f), m4(12, 0.0f);
    for (int p = 0; p < 3; ++p) {
        m1[p * 4] = m2[p * 4] = m3[p * 4] = 1.0f;
        m4[p * 4] = (p == 1) ? -1.0f : 1.0f;
    }
    CHECK(wilson_plaquette_score(m1.data(), m2.data(), m3.data(), m4.data(),
                                12, &tr, &def, false) == 0);
    CHECK(def > 0.5 && def <= 2.0 + 1e-5);
    // p=0,2 are identity loops (trace +1, defect 0); p=1 has q_loop=-1
    // (trace -1, defect 2). Averages over 3 plaquettes: trace=1/3, defect=2/3.
    CHECK(std::fabs(tr - 1.0 / 3.0) < 1e-5);
    CHECK(std::fabs(def - 2.0 / 3.0) < 1e-5);

    // 4x4 complex unitary mode (n_edges == 32).
    const Ghrr4x4 id_m = ghrr_identity();
    Ghrr4x4 flip_m = id_m;
    for (int i = 0; i < 4; ++i) {
        flip_m.re[i * 4 + i] = -1.0f;
    }
    float u_id[32] = {};
    float u_flip[32] = {};
    pack_ghrr_32(id_m, u_id);
    pack_ghrr_32(flip_m, u_flip);

    double ctr = 0.0, cdef = 0.0;
    CHECK(wilson_plaquette_score(u_id, u_id, u_id, u_id, 32, &ctr, &cdef, false) == 0);
    CHECK(cdef < 1e-5);
    CHECK(std::fabs(ctr - 1.0) < 1e-6);

    CHECK(wilson_plaquette_score(u_id, u_id, u_id, u_flip, 32, &ctr, &cdef, false) == 0);
    CHECK(cdef > 1.5 && cdef <= 2.0 + 1e-6);
    double ctr_s = 0.0, cdef_s = 0.0;
    CHECK(wilson_plaquette_score(u_id, u_id, u_id, u_flip, 32, &ctr_s, &cdef_s, true) == 0);
    CHECK(std::fabs(cdef - cdef_s) <= 1e-5);
    CHECK(std::fabs(ctr - ctr_s) <= 1e-5);

    // Fail-closed validation.
    CHECK(wilson_plaquette_score(nullptr, q_id, q_id, q_id, 4, &tr, &def) == -1);
    CHECK(wilson_plaquette_score(q_id, q_id, q_id, q_id, 4, nullptr, &def) == -1);
    CHECK(wilson_plaquette_score(q_id, q_id, q_id, q_id, 0, &tr, &def) == -2);
    CHECK(wilson_plaquette_score(q_id, q_id, q_id, q_id, 6, &tr, &def) == -2);
    const float q_zero[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    CHECK(wilson_plaquette_score(q_zero, q_id, q_id, q_id, 4, &tr, &def) == -3);
    const float q_nan[4] = {std::numeric_limits<float>::quiet_NaN(), 1.0f, 0.0f, 0.0f};
    CHECK(wilson_plaquette_score(q_nan, q_id, q_id, q_id, 4, &tr, &def) == -3);
}

void test_syntergic_relaxation() {
    constexpr uint32_t kRows = 4, kCols = 4;
    constexpr size_t kN = kRows * kCols;
    std::vector<float> phi(kN), source(kN);
    XorShift64 rng(0x5177E061ULL);
    for (size_t i = 0; i < kN; ++i) {
        phi[i] = static_cast<float>(rng.next_signed() * 2.0);
        source[i] = static_cast<float>(std::sin(static_cast<double>(i) * 0.4));
    }

    // Single-step descent never increases energy.
    double prev_energy = std::numeric_limits<double>::infinity();
    for (int iter = 0; iter < 8; ++iter) {
        SyntergicResult res{};
        CHECK(relax_syntergic_field(phi.data(), source.data(), kRows, kCols,
                                    0.25f, 0.1f, 1, &res, false) == 0);
        CHECK(std::isfinite(res.energy_before));
        CHECK(std::isfinite(res.energy_after));
        CHECK(res.energy_after <= res.energy_before + 1e-6);
        if (iter > 0) {
            CHECK(res.energy_after <= prev_energy + 1e-6);
        }
        CHECK(res.iters_run <= 1u);
        CHECK(std::isfinite(res.final_grad_norm) && res.final_grad_norm >= 0.0);
        CHECK(std::isfinite(res.contraction_rho) && res.contraction_rho >= 0.0);
        prev_energy = res.energy_after;
    }

    // Multi-iteration convergence from same starting point.
    std::vector<float> phi2(kN), source2(kN);
    XorShift64 rng2(0x5177E061ULL);
    for (size_t i = 0; i < kN; ++i) {
        phi2[i] = static_cast<float>(rng2.next_signed() * 2.0);
        source2[i] = static_cast<float>(std::sin(static_cast<double>(i) * 0.4));
    }
    SyntergicResult multi{};
    CHECK(relax_syntergic_field(phi2.data(), source2.data(), kRows, kCols,
                                0.25f, 0.1f, 64, &multi, false) == 0);
    CHECK(multi.iters_run >= 1u && multi.iters_run <= 64u);
    CHECK(multi.energy_after < multi.energy_before);
    CHECK(multi.final_grad_norm < std::sqrt(2.0 * multi.energy_before) + 1e-6);

    // Scalar vs default energy parity.
    std::vector<float> phi3 = phi2;
    std::vector<float> phi4 = phi2;
    SyntergicResult rs{}, rf{};
    CHECK(relax_syntergic_field(phi3.data(), source2.data(), kRows, kCols,
                                0.25f, 0.1f, 4, &rs, true) == 0);
    CHECK(relax_syntergic_field(phi4.data(), source2.data(), kRows, kCols,
                                0.25f, 0.1f, 4, &rf, false) == 0);
    CHECK(std::fabs(rs.energy_before - rf.energy_before) <= 1e-4);
    CHECK(std::fabs(rs.energy_after - rf.energy_after) <= 1e-3);

    // max_iters == 0 is a no-op with zero iterations run.
    std::vector<float> phi0 = phi2;
    SyntergicResult zero{};
    CHECK(relax_syntergic_field(phi0.data(), source2.data(), kRows, kCols,
                                0.25f, 0.1f, 0, &zero, true) == 0);
    CHECK(zero.iters_run == 0u);
    CHECK(zero.energy_after == zero.energy_before);

    // out=nullptr still updates field and succeeds.
    std::vector<float> phi_null = phi2;
    CHECK(relax_syntergic_field(phi_null.data(), source2.data(), kRows, kCols,
                                0.25f, 0.1f, 2, nullptr, true) == 0);

    // Fail-closed validation.
    CHECK(relax_syntergic_field(nullptr, source2.data(), kRows, kCols, 0.25f, 0.1f, 1, nullptr) == -1);
    CHECK(relax_syntergic_field(phi2.data(), nullptr, kRows, kCols, 0.25f, 0.1f, 1, nullptr) == -1);
    CHECK(relax_syntergic_field(phi2.data(), source2.data(), 0, kCols, 0.25f, 0.1f, 1, nullptr) == -2);
    CHECK(relax_syntergic_field(phi2.data(), source2.data(), kRows, 0, 0.25f, 0.1f, 1, nullptr) == -2);
    CHECK(relax_syntergic_field(phi2.data(), source2.data(), kRows, kCols, -0.1f, 0.1f, 1, nullptr) == -2);
    CHECK(relax_syntergic_field(phi2.data(), source2.data(), kRows, kCols, 0.25f, 0.0f, 1, nullptr) == -2);
    CHECK(relax_syntergic_field(phi2.data(), source2.data(), kRows, kCols,
                                std::numeric_limits<float>::quiet_NaN(), 0.1f, 1, nullptr) == -3);
    std::vector<float> bad = phi2;
    bad[3] = std::numeric_limits<float>::infinity();
    CHECK(relax_syntergic_field(bad.data(), source2.data(), kRows, kCols, 0.25f, 0.1f, 1, nullptr) == -3);
}

void test_fft_and_wiener() {
    constexpr double kPi = 3.14159265358979323846;

    // Impulse at n=0 -> flat complex spectrum of ones.
    {
        std::vector<float> re = {1.0f, 0.0f, 0.0f, 0.0f};
        std::vector<float> im = {0.0f, 0.0f, 0.0f, 0.0f};
        CHECK(radix2_fft(re.data(), im.data(), 4, true) == 0);
        for (size_t k = 0; k < 4; ++k) {
            CHECK(std::fabs(re[k] - 1.0f) < 1e-5f);
            CHECK(std::fabs(im[k]) < 1e-5f);
        }
    }
    // Constant signal of length 8 -> DC bin 8, all others zero.
    {
        std::vector<float> re(8, 1.0f);
        std::vector<float> im(8, 0.0f);
        CHECK(radix2_fft(re.data(), im.data(), 8, false) == 0);
        CHECK(std::fabs(re[0] - 8.0f) < 1e-4f);
        for (size_t k = 1; k < 8; ++k) {
            CHECK(std::fabs(re[k]) < 1e-4f);
            CHECK(std::fabs(im[k]) < 1e-4f);
        }
    }
    // Sine wave energy lands on the expected positive/negative frequency bins.
    {
        constexpr uint32_t N = 64;
        std::vector<float> re(N), im(N, 0.0f);
        for (uint32_t i = 0; i < N; ++i) {
            re[i] = static_cast<float>(std::sin(2.0 * kPi * 4.0 * i / N));
        }
        CHECK(radix2_fft(re.data(), im.data(), N, false) == 0);
        CHECK(std::fabs(re[4]) < 0.5f);
        CHECK(std::fabs(im[4] + 32.0f) < 0.5f);
        CHECK(std::fabs(im[N - 4] - 32.0f) < 0.5f);
    }

    // Scalar vs default parity on a deterministic waveform.
    {
        constexpr uint32_t N = 128;
        std::vector<float> re_s(N), im_s(N, 0.0f), re_f(N), im_f(N, 0.0f);
        XorShift64 rng(0xA5A5F00DULL);
        for (uint32_t i = 0; i < N; ++i) {
            re_s[i] = static_cast<float>(0.5 * std::sin(0.13 * i) + 0.3 * rng.next_signed());
        }
        re_f = re_s;
        CHECK(radix2_fft(re_s.data(), im_s.data(), N, true) == 0);
        CHECK(radix2_fft(re_f.data(), im_f.data(), N, false) == 0);
        double max_diff = 0.0;
        for (uint32_t i = 0; i < N; ++i) {
            max_diff = std::max(max_diff, std::fabs(static_cast<double>(re_s[i] - re_f[i])));
            max_diff = std::max(max_diff, std::fabs(static_cast<double>(im_s[i] - im_f[i])));
        }
        CHECK(max_diff <= 1e-3);
    }

    // Validation failures.
    {
        std::vector<float> re = {1.0f, 0.0f, 0.0f, 0.0f};
        std::vector<float> im = {0.0f, 0.0f, 0.0f, 0.0f};
        CHECK(radix2_fft(nullptr, im.data(), 4) == -1);
        CHECK(radix2_fft(re.data(), nullptr, 4) == -1);
        CHECK(radix2_fft(re.data(), im.data(), 0) == -2);
        CHECK(radix2_fft(re.data(), im.data(), 3) == -2);
        re[2] = std::numeric_limits<float>::quiet_NaN();
        CHECK(radix2_fft(re.data(), im.data(), 4) == -3);
    }

    // Wiener spectral flatness: pure tone near 0, white noise near 0.56.
    {
        constexpr uint32_t N = 256;
        std::vector<float> tone(N), noise(N);
        XorShift64 rng(0xBEEFFACEULL);
        for (uint32_t i = 0; i < N; ++i) {
            tone[i] = static_cast<float>(std::sin(2.0 * kPi * 16.0 * i / N));
            noise[i] = static_cast<float>(rng.next_signed());
        }
        double flat_t = 1.0, flat_n = 0.0, flat_t_s = 1.0, flat_n_s = 0.0;
        CHECK(wiener_spectral_flatness(tone.data(), N, &flat_t, false) == 0);
        CHECK(wiener_spectral_flatness(noise.data(), N, &flat_n, false) == 0);
        CHECK(flat_t < 0.15 && flat_t >= 0.0);
        CHECK(flat_n > 0.50 && flat_n <= 1.0);
        CHECK(wiener_spectral_flatness(tone.data(), N, &flat_t_s, true) == 0);
        CHECK(wiener_spectral_flatness(noise.data(), N, &flat_n_s, true) == 0);
        CHECK(std::fabs(flat_t - flat_t_s) <= 1e-5);
        CHECK(std::fabs(flat_n - flat_n_s) <= 1e-5);

        double flat = 1.0;
        CHECK(wiener_spectral_flatness(nullptr, N, &flat) == -1);
        CHECK(wiener_spectral_flatness(tone.data(), N, nullptr) == -1);
        CHECK(wiener_spectral_flatness(tone.data(), 3, &flat) == -2);
        std::vector<float> nan = tone;
        nan[7] = std::numeric_limits<float>::quiet_NaN();
        CHECK(wiener_spectral_flatness(nan.data(), N, &flat) == -3);
    }
}

} // namespace

int main() {
    test_dispatch_telemetry();
    test_ghrr_algebra();
    test_wilson_plaquette();
    test_syntergic_relaxation();
    test_fft_and_wiener();
    std::printf("native_physics: %d passed, %d failed\n", g_tr.passed, g_tr.failed);
    return g_tr.failed == 0 ? 0 : 1;
}
