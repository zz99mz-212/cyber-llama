// SPDX-License-Identifier: MIT
// Provenance-Declaration: cyber-llama fork addition (commit 128a487c7, module native_physics; rights MIT-llama-fork; base LICENSE MIT, NOTICE.cyber.md).
// Origin: original-invention.
// Clean-room: authored for cyber-llama from published algorithms, standard mathematics, public specifications and concept-level design notes; no third-party or sibling-repository code copied (NOTICE.cyber.md section 2).
// Provenance note: author declaration observed on disk; not an independent legal attestation.
#include "cyber_llama/native_physics.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <new>
#include <vector>

#if defined(__x86_64__) || defined(_M_X64)
#    include <immintrin.h>
#    define CYBER_LLAMA_PHYS_X86_64 1
#else
#    define CYBER_LLAMA_PHYS_X86_64 0
#endif

namespace cyber_llama::physics {

namespace {

constexpr double kTwoPi = 6.283185307179586476925286766559;

std::atomic<uint64_t> g_avx2_calls{0};
std::atomic<uint64_t> g_scalar_calls{0};

bool detect_avx2_fma() noexcept {
#if CYBER_LLAMA_PHYS_X86_64 && (defined(__GNUC__) || defined(__clang__))
    static const bool supported = []() noexcept {
        __builtin_cpu_init();
        return (__builtin_cpu_supports("avx2") != 0) &&
               (__builtin_cpu_supports("fma") != 0);
    }();
    return supported;
#else
    return false;
#endif
}

inline void record_dispatch(bool used_avx2) noexcept {
    if (used_avx2) {
        g_avx2_calls.fetch_add(1, std::memory_order_relaxed);
    } else {
        g_scalar_calls.fetch_add(1, std::memory_order_relaxed);
    }
}

inline bool should_use_avx2(bool force_scalar) noexcept {
    return !force_scalar && detect_avx2_fma();
}

inline bool is_power_of_two(uint32_t n) noexcept {
    return n >= 2u && (n & (n - 1u)) == 0u;
}

inline bool all_finite(const float* data, size_t count) noexcept {
    for (size_t i = 0; i < count; ++i) {
        if (!std::isfinite(data[i])) {
            return false;
        }
    }
    return true;
}

#if CYBER_LLAMA_PHYS_X86_64 && (defined(__GNUC__) || defined(__clang__))
__attribute__((noinline, target("avx2,fma")))
inline double hsum_m256_double(__m256 v) noexcept {
    alignas(16) float lo[4];
    alignas(16) float hi[4];
    _mm_storeu_ps(lo, _mm256_castps256_ps128(v));
    _mm_storeu_ps(hi, _mm256_extractf128_ps(v, 1));
    return (static_cast<double>(lo[0]) + static_cast<double>(lo[1])) +
           (static_cast<double>(lo[2]) + static_cast<double>(lo[3])) +
           (static_cast<double>(hi[0]) + static_cast<double>(hi[1])) +
           (static_cast<double>(hi[2]) + static_cast<double>(hi[3]));
}

__attribute__((noinline, target("avx2,fma")))
inline double hsum_m256d(__m256d v) noexcept {
    double buf[4];
    _mm256_storeu_pd(buf, v);
    return (buf[0] + buf[1]) + (buf[2] + buf[3]);
}
#endif

// ===========================================================================
// 1. Syntergic Lattice Field Relaxation kernels
// ===========================================================================

double syntergic_energy_and_grad_scalar(
    const float* phi,
    const float* source,
    float*       grad,
    uint32_t     rows,
    uint32_t     cols,
    float        coupling,
    double*      out_grad_norm_sq) noexcept {
    const double c = static_cast<double>(coupling);
    double anchor_sum = 0.0;
    double edge_sum   = 0.0;
    double gnorm_sq   = 0.0;

    for (uint32_t r = 0; r < rows; ++r) {
        const size_t row_off = static_cast<size_t>(r) * cols;
        const bool has_up    = (r > 0);
        const bool has_down  = (r + 1u < rows);

        for (uint32_t j = 0; j < cols; ++j) {
            const size_t idx   = row_off + j;
            const float  p     = phi[idx];
            const float  diff  = p - source[idx];
            const bool has_l   = (j > 0);
            const bool has_r   = (j + 1u < cols);

            float deg  = 0.0f;
            float nsum = 0.0f;
            if (has_l) {
                const float pl = phi[idx - 1u];
                deg  += 1.0f;
                nsum += pl;
            }
            if (has_r) {
                const float pr = phi[idx + 1u];
                deg  += 1.0f;
                nsum += pr;
                const double d = static_cast<double>(p - pr);
                edge_sum += d * d;
            }
            if (has_up) {
                const float pu = phi[idx - cols];
                deg  += 1.0f;
                nsum += pu;
            }
            if (has_down) {
                const float pd = phi[idx + cols];
                deg  += 1.0f;
                nsum += pd;
                const double d = static_cast<double>(p - pd);
                edge_sum += d * d;
            }

            const float g = diff + coupling * (deg * p - nsum);
            if (grad != nullptr) {
                grad[idx] = g;
                gnorm_sq += static_cast<double>(g) * static_cast<double>(g);
            }
            anchor_sum += static_cast<double>(diff) * static_cast<double>(diff);
        }
    }

    if (out_grad_norm_sq != nullptr) {
        *out_grad_norm_sq = gnorm_sq;
    }
    return 0.5 * anchor_sum + 0.5 * c * edge_sum;
}

void syntergic_step_scalar(
    const float* phi,
    const float* grad,
    float*       next_phi,
    size_t       total,
    float        step) noexcept {
    for (size_t i = 0; i < total; ++i) {
        next_phi[i] = phi[i] - step * grad[i];
    }
}

#if CYBER_LLAMA_PHYS_X86_64 && (defined(__GNUC__) || defined(__clang__))
__attribute__((noinline, target("avx2,fma")))
double syntergic_energy_and_grad_avx2(
    const float* phi,
    const float* source,
    float*       grad,
    uint32_t     rows,
    uint32_t     cols,
    float        coupling,
    double*      out_grad_norm_sq) noexcept {
    const double c          = static_cast<double>(coupling);
    const __m256 v_coupling = _mm256_set1_ps(coupling);

    double anchor_sum = 0.0;
    double edge_sum   = 0.0;
    double gnorm_sq   = 0.0;

    for (uint32_t r = 0; r < rows; ++r) {
        const size_t row_off = static_cast<size_t>(r) * cols;
        const bool   has_up  = (r > 0);
        const bool   has_dn  = (r + 1u < rows);

        const float deg_mid_scalar = 2.0f + (has_up ? 1.0f : 0.0f) + (has_dn ? 1.0f : 0.0f);
        const __m256 v_deg_mid = _mm256_set1_ps(deg_mid_scalar);

        uint32_t j = 0;

        // Left boundary column (j = 0)
        if (cols > 0) {
            const size_t idx  = row_off;
            const float  p    = phi[idx];
            const float  diff = p - source[idx];
            float deg  = 0.0f;
            float nsum = 0.0f;
            if (cols > 1u) {
                const float pr = phi[idx + 1u];
                deg  += 1.0f;
                nsum += pr;
                const double d = static_cast<double>(p - pr);
                edge_sum += d * d;
            }
            if (has_up) {
                deg  += 1.0f;
                nsum += phi[idx - cols];
            }
            if (has_dn) {
                const float pd = phi[idx + cols];
                deg  += 1.0f;
                nsum += pd;
                const double d = static_cast<double>(p - pd);
                edge_sum += d * d;
            }
            const float g = diff + coupling * (deg * p - nsum);
            if (grad != nullptr) {
                grad[idx] = g;
                gnorm_sq += static_cast<double>(g) * static_cast<double>(g);
            }
            anchor_sum += static_cast<double>(diff) * static_cast<double>(diff);
            j = 1u;
        }

        // Interior columns in blocks of 8 using unaligned AVX2+FMA loads/stores
        const uint32_t limit = (cols > 1u) ? (cols - 1u) : 0u;
        __m256d v_anchor_lo = _mm256_setzero_pd();
        __m256d v_anchor_hi = _mm256_setzero_pd();
        __m256d v_edge_lo   = _mm256_setzero_pd();
        __m256d v_edge_hi   = _mm256_setzero_pd();
        __m256d v_gnorm_lo  = _mm256_setzero_pd();
        __m256d v_gnorm_hi  = _mm256_setzero_pd();

        for (; j + 8u <= limit; j += 8u) {
            const size_t idx   = row_off + j;
            const __m256 p     = _mm256_loadu_ps(phi + idx);
            const __m256 s     = _mm256_loadu_ps(source + idx);
            const __m256 diff  = _mm256_sub_ps(p, s);
            const __m256 pl    = _mm256_loadu_ps(phi + idx - 1u);
            const __m256 pr    = _mm256_loadu_ps(phi + idx + 1u);

            __m256 nsum = _mm256_add_ps(pl, pr);

            const __m256 dr = _mm256_sub_ps(p, pr);
            const __m256d dr_lo = _mm256_cvtps_pd(_mm256_castps256_ps128(dr));
            const __m256d dr_hi = _mm256_cvtps_pd(_mm256_extractf128_ps(dr, 1));
            v_edge_lo = _mm256_fmadd_pd(dr_lo, dr_lo, v_edge_lo);
            v_edge_hi = _mm256_fmadd_pd(dr_hi, dr_hi, v_edge_hi);

            if (has_up) {
                const __m256 pu = _mm256_loadu_ps(phi + idx - cols);
                nsum = _mm256_add_ps(nsum, pu);
            }
            if (has_dn) {
                const __m256 pd = _mm256_loadu_ps(phi + idx + cols);
                nsum = _mm256_add_ps(nsum, pd);
                const __m256 dd = _mm256_sub_ps(p, pd);
                const __m256d dd_lo = _mm256_cvtps_pd(_mm256_castps256_ps128(dd));
                const __m256d dd_hi = _mm256_cvtps_pd(_mm256_extractf128_ps(dd, 1));
                v_edge_lo = _mm256_fmadd_pd(dd_lo, dd_lo, v_edge_lo);
                v_edge_hi = _mm256_fmadd_pd(dd_hi, dd_hi, v_edge_hi);
            }

            const __m256 lap = _mm256_fmsub_ps(v_deg_mid, p, nsum);
            const __m256 g   = _mm256_fmadd_ps(v_coupling, lap, diff);

            if (grad != nullptr) {
                _mm256_storeu_ps(grad + idx, g);
                const __m256d g_lo = _mm256_cvtps_pd(_mm256_castps256_ps128(g));
                const __m256d g_hi = _mm256_cvtps_pd(_mm256_extractf128_ps(g, 1));
                v_gnorm_lo = _mm256_fmadd_pd(g_lo, g_lo, v_gnorm_lo);
                v_gnorm_hi = _mm256_fmadd_pd(g_hi, g_hi, v_gnorm_hi);
            }
            const __m256d d_lo = _mm256_cvtps_pd(_mm256_castps256_ps128(diff));
            const __m256d d_hi = _mm256_cvtps_pd(_mm256_extractf128_ps(diff, 1));
            v_anchor_lo = _mm256_fmadd_pd(d_lo, d_lo, v_anchor_lo);
            v_anchor_hi = _mm256_fmadd_pd(d_hi, d_hi, v_anchor_hi);
        }

        anchor_sum += hsum_m256d(_mm256_add_pd(v_anchor_lo, v_anchor_hi));
        edge_sum   += hsum_m256d(_mm256_add_pd(v_edge_lo, v_edge_hi));
        gnorm_sq   += hsum_m256d(_mm256_add_pd(v_gnorm_lo, v_gnorm_hi));

        // Scalar tail including right boundary column (j = cols - 1)
        for (; j < cols; ++j) {
            const size_t idx  = row_off + j;
            const float  p    = phi[idx];
            const float  diff = p - source[idx];
            const bool has_l  = (j > 0);
            const bool has_r  = (j + 1u < cols);

            float deg  = 0.0f;
            float nsum = 0.0f;
            if (has_l) {
                deg  += 1.0f;
                nsum += phi[idx - 1u];
            }
            if (has_r) {
                const float pr = phi[idx + 1u];
                deg  += 1.0f;
                nsum += pr;
                const double d = static_cast<double>(p - pr);
                edge_sum += d * d;
            }
            if (has_up) {
                deg  += 1.0f;
                nsum += phi[idx - cols];
            }
            if (has_dn) {
                const float pd = phi[idx + cols];
                deg  += 1.0f;
                nsum += pd;
                const double d = static_cast<double>(p - pd);
                edge_sum += d * d;
            }
            const float g = diff + coupling * (deg * p - nsum);
            if (grad != nullptr) {
                grad[idx] = g;
                gnorm_sq += static_cast<double>(g) * static_cast<double>(g);
            }
            anchor_sum += static_cast<double>(diff) * static_cast<double>(diff);
        }
    }

    if (out_grad_norm_sq != nullptr) {
        *out_grad_norm_sq = gnorm_sq;
    }
    return 0.5 * anchor_sum + 0.5 * c * edge_sum;
}

__attribute__((noinline, target("avx2,fma")))
void syntergic_step_avx2(
    const float* phi,
    const float* grad,
    float*       next_phi,
    size_t       total,
    float        step) noexcept {
    const __m256 v_step = _mm256_set1_ps(step);
    size_t i = 0;
    for (; i + 8u <= total; i += 8u) {
        const __m256 vp = _mm256_loadu_ps(phi + i);
        const __m256 vg = _mm256_loadu_ps(grad + i);
        const __m256 vn = _mm256_fnmadd_ps(v_step, vg, vp);
        _mm256_storeu_ps(next_phi + i, vn);
    }
    for (; i < total; ++i) {
        next_phi[i] = phi[i] - step * grad[i];
    }
}
#endif

// ===========================================================================
// 2. GHRR 4x4 Complex Matrix Multiply kernels
// ===========================================================================

Ghrr4x4 ghrr_mul_scalar(const Ghrr4x4& a, const Ghrr4x4& b) noexcept {
    Ghrr4x4 c{};
    for (int r = 0; r < 4; ++r) {
        for (int col = 0; col < 4; ++col) {
            float sr = 0.0f;
            float si = 0.0f;
            for (int k = 0; k < 4; ++k) {
                const float ar = a.re[r * 4 + k];
                const float ai = a.im[r * 4 + k];
                const float br = b.re[k * 4 + col];
                const float bi = b.im[k * 4 + col];
                sr += ar * br - ai * bi;
                si += ar * bi + ai * br;
            }
            c.re[r * 4 + col] = sr;
            c.im[r * 4 + col] = si;
        }
    }
    return c;
}

#if CYBER_LLAMA_PHYS_X86_64 && (defined(__GNUC__) || defined(__clang__))
// Loads 4 complex entries (8 floats: [re0..re3, im0..im3]) per __m256 row.
__attribute__((noinline, target("avx2,fma")))
Ghrr4x4 ghrr_mul_avx2(const Ghrr4x4& a, const Ghrr4x4& b) noexcept {
    __m256 b_ri[4];
    __m256 b_ir[4];
    for (int k = 0; k < 4; ++k) {
        const __m128 br = _mm_loadu_ps(&b.re[k * 4]);
        const __m128 bi = _mm_loadu_ps(&b.im[k * 4]);
        b_ri[k] = _mm256_insertf128_ps(_mm256_castps128_ps256(br), bi, 1);
        b_ir[k] = _mm256_permute2f128_ps(b_ri[k], b_ri[k], 0x01);
    }

    const __m256 sign_mask = _mm256_set_ps(
        1.0f, 1.0f, 1.0f, 1.0f, -1.0f, -1.0f, -1.0f, -1.0f);

    Ghrr4x4 c{};
    for (int r = 0; r < 4; ++r) {
        __m256 acc = _mm256_setzero_ps();
        for (int k = 0; k < 4; ++k) {
            const float ar = a.re[r * 4 + k];
            const float ai = a.im[r * 4 + k];
            const __m256 v_ar = _mm256_set1_ps(ar);
            const __m256 v_ai = _mm256_mul_ps(_mm256_set1_ps(ai), sign_mask);
            acc = _mm256_fmadd_ps(v_ar, b_ri[k], acc);
            acc = _mm256_fmadd_ps(v_ai, b_ir[k], acc);
        }
        _mm_storeu_ps(&c.re[r * 4], _mm256_castps256_ps128(acc));
        _mm_storeu_ps(&c.im[r * 4], _mm256_extractf128_ps(acc, 1));
    }
    return c;
}
#endif

// Applies left-multiplication by a complex Givens rotation on rows (i, j):
//   [  c           s*exp(+i*phi) ]
//   [ -s*exp(-i*phi)  c          ]
void apply_givens_left(Ghrr4x4& u, int i, int j, float alpha, float phi) noexcept {
    const float c  = std::cos(alpha);
    const float s  = std::sin(alpha);
    const float er = s * std::cos(phi);
    const float ei = s * std::sin(phi);

    for (int col = 0; col < 4; ++col) {
        const float ir = u.re[i * 4 + col];
        const float ii = u.im[i * 4 + col];
        const float jr = u.re[j * 4 + col];
        const float ji = u.im[j * 4 + col];

        // row_i' = c * row_i + (er + i*ei) * row_j
        u.re[i * 4 + col] = c * ir + (er * jr - ei * ji);
        u.im[i * 4 + col] = c * ii + (er * ji + ei * jr);

        // row_j' = (-er + i*ei) * row_i + c * row_j
        u.re[j * 4 + col] = (-er * ir - ei * ii) + c * jr;
        u.im[j * 4 + col] = (-er * ii + ei * ir) + c * ji;
    }
}

// ===========================================================================
// 3. Wilson Plaquette helpers (SU(2) quaternion & 4x4 unitary)
// ===========================================================================

struct Quat {
    float w, x, y, z;
};

inline Quat quat_mul(const Quat& a, const Quat& b) noexcept {
    return {
        a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z,
        a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y,
        a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x,
        a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w
    };
}

inline Quat quat_conj(const Quat& q) noexcept {
    return {q.w, -q.x, -q.y, -q.z};
}

inline bool quat_normalize(const float* ptr, Quat* out) noexcept {
    const float w = ptr[0];
    const float x = ptr[1];
    const float y = ptr[2];
    const float z = ptr[3];
    const double n2 = static_cast<double>(w) * w + static_cast<double>(x) * x +
                      static_cast<double>(y) * y + static_cast<double>(z) * z;
    if (!std::isfinite(n2) || n2 <= 1e-12) {
        return false;
    }
    const float inv = static_cast<float>(1.0 / std::sqrt(n2));
    out->w = w * inv;
    out->x = x * inv;
    out->y = y * inv;
    out->z = z * inv;
    return true;
}

int32_t wilson_quat_scalar(
    const float* u1,
    const float* u2,
    const float* u3,
    const float* u4,
    int32_t      n_plaq,
    double*      out_trace,
    double*      out_defect) noexcept {
    double sum_trace  = 0.0;
    double sum_defect = 0.0;

    for (int32_t p = 0; p < n_plaq; ++p) {
        const int32_t off = p * 4;
        Quat q1{}, q2{}, q3{}, q4{};
        if (!quat_normalize(u1 + off, &q1) ||
            !quat_normalize(u2 + off, &q2) ||
            !quat_normalize(u3 + off, &q3) ||
            !quat_normalize(u4 + off, &q4)) {
            return -3;
        }
        const Quat q12   = quat_mul(q1, q2);
        const Quat q34d  = quat_mul(quat_conj(q3), quat_conj(q4));
        const Quat qloop = quat_mul(q12, q34d);
        const double h   = std::clamp(static_cast<double>(qloop.w), -1.0, 1.0);
        sum_trace  += h;
        sum_defect += (1.0 - h);
    }

    const double inv_n = 1.0 / static_cast<double>(n_plaq);
    *out_trace  = sum_trace * inv_n;
    *out_defect = sum_defect * inv_n;
    return 0;
}

#if CYBER_LLAMA_PHYS_X86_64 && (defined(__GNUC__) || defined(__clang__))
__attribute__((noinline, target("avx2,fma")))
int32_t wilson_quat_avx2(
    const float* u1,
    const float* u2,
    const float* u3,
    const float* u4,
    int32_t      n_plaq,
    double*      out_trace,
    double*      out_defect) noexcept {
    double sum_trace  = 0.0;
    double sum_defect = 0.0;
    int32_t p = 0;

    const __m256 v_min = _mm256_set1_ps(-1.0f);
    const __m256 v_max = _mm256_set1_ps(1.0f);
    const __m256 v_one = _mm256_set1_ps(1.0f);

    for (; p + 8 <= n_plaq; p += 8) {
        float w1[8], x1[8], y1[8], z1[8];
        float w2[8], x2[8], y2[8], z2[8];
        float w3[8], x3[8], y3[8], z3[8];
        float w4[8], x4[8], y4[8], z4[8];

        for (int k = 0; k < 8; ++k) {
            const int32_t off = (p + k) * 4;
            Quat q1{}, q2{}, q3{}, q4{};
            if (!quat_normalize(u1 + off, &q1) ||
                !quat_normalize(u2 + off, &q2) ||
                !quat_normalize(u3 + off, &q3) ||
                !quat_normalize(u4 + off, &q4)) {
                return -3;
            }
            w1[k] = q1.w; x1[k] = q1.x; y1[k] = q1.y; z1[k] = q1.z;
            w2[k] = q2.w; x2[k] = q2.x; y2[k] = q2.y; z2[k] = q2.z;
            // conj(q3), conj(q4)
            w3[k] = q3.w; x3[k] = -q3.x; y3[k] = -q3.y; z3[k] = -q3.z;
            w4[k] = q4.w; x4[k] = -q4.x; y4[k] = -q4.y; z4[k] = -q4.z;
        }

        const __m256 vw1 = _mm256_loadu_ps(w1), vx1 = _mm256_loadu_ps(x1);
        const __m256 vy1 = _mm256_loadu_ps(y1), vz1 = _mm256_loadu_ps(z1);
        const __m256 vw2 = _mm256_loadu_ps(w2), vx2 = _mm256_loadu_ps(x2);
        const __m256 vy2 = _mm256_loadu_ps(y2), vz2 = _mm256_loadu_ps(z2);
        const __m256 vw3 = _mm256_loadu_ps(w3), vx3 = _mm256_loadu_ps(x3);
        const __m256 vy3 = _mm256_loadu_ps(y3), vz3 = _mm256_loadu_ps(z3);
        const __m256 vw4 = _mm256_loadu_ps(w4), vx4 = _mm256_loadu_ps(x4);
        const __m256 vy4 = _mm256_loadu_ps(y4), vz4 = _mm256_loadu_ps(z4);

        // q12 = q1 * q2
        const __m256 w12 = _mm256_fnmadd_ps(vz1, vz2, _mm256_fnmadd_ps(vy1, vy2, _mm256_fnmadd_ps(vx1, vx2, _mm256_mul_ps(vw1, vw2))));
        const __m256 x12 = _mm256_fnmadd_ps(vz1, vy2, _mm256_fmadd_ps(vy1, vz2, _mm256_fmadd_ps(vx1, vw2, _mm256_mul_ps(vw1, vx2))));
        const __m256 y12 = _mm256_fmadd_ps(vz1, vx2, _mm256_fmadd_ps(vy1, vw2, _mm256_fnmadd_ps(vx1, vz2, _mm256_mul_ps(vw1, vy2))));
        const __m256 z12 = _mm256_fmadd_ps(vz1, vw2, _mm256_fnmadd_ps(vy1, vx2, _mm256_fmadd_ps(vx1, vy2, _mm256_mul_ps(vw1, vz2))));

        // q34 = conj(q3) * conj(q4)
        const __m256 w34 = _mm256_fnmadd_ps(vz3, vz4, _mm256_fnmadd_ps(vy3, vy4, _mm256_fnmadd_ps(vx3, vx4, _mm256_mul_ps(vw3, vw4))));
        const __m256 x34 = _mm256_fnmadd_ps(vz3, vy4, _mm256_fmadd_ps(vy3, vz4, _mm256_fmadd_ps(vx3, vw4, _mm256_mul_ps(vw3, vx4))));
        const __m256 y34 = _mm256_fmadd_ps(vz3, vx4, _mm256_fmadd_ps(vy3, vw4, _mm256_fnmadd_ps(vx3, vz4, _mm256_mul_ps(vw3, vy4))));
        const __m256 z34 = _mm256_fmadd_ps(vz3, vw4, _mm256_fnmadd_ps(vy3, vx4, _mm256_fmadd_ps(vx3, vy4, _mm256_mul_ps(vw3, vz4))));

        // Only real part w of q_loop = q12 * q34 is needed for holonomy trace
        const __m256 wloop = _mm256_fnmadd_ps(z12, z34, _mm256_fnmadd_ps(y12, y34, _mm256_fnmadd_ps(x12, x34, _mm256_mul_ps(w12, w34))));
        const __m256 h     = _mm256_min_ps(v_max, _mm256_max_ps(v_min, wloop));
        const __m256 d     = _mm256_sub_ps(v_one, h);

        sum_trace  += hsum_m256_double(h);
        sum_defect += hsum_m256_double(d);
    }

    for (; p < n_plaq; ++p) {
        const int32_t off = p * 4;
        Quat q1{}, q2{}, q3{}, q4{};
        if (!quat_normalize(u1 + off, &q1) ||
            !quat_normalize(u2 + off, &q2) ||
            !quat_normalize(u3 + off, &q3) ||
            !quat_normalize(u4 + off, &q4)) {
            return -3;
        }
        const Quat q12   = quat_mul(q1, q2);
        const Quat q34d  = quat_mul(quat_conj(q3), quat_conj(q4));
        const Quat qloop = quat_mul(q12, q34d);
        const double h   = std::clamp(static_cast<double>(qloop.w), -1.0, 1.0);
        sum_trace  += h;
        sum_defect += (1.0 - h);
    }

    const double inv_n = 1.0 / static_cast<double>(n_plaq);
    *out_trace  = sum_trace * inv_n;
    *out_defect = sum_defect * inv_n;
    return 0;
}
#endif

inline Ghrr4x4 load_ghrr_packed(const float* p) noexcept {
    Ghrr4x4 m{};
    for (int i = 0; i < 16; ++i) {
        m.re[i] = p[i];
        m.im[i] = p[16 + i];
    }
    return m;
}

// ===========================================================================
// 4. Radix-2 FFT kernels
// ===========================================================================

void fft_bit_reverse(float* re, float* im, uint32_t n) noexcept {
    uint32_t j = 0;
    for (uint32_t i = 1; i < n; ++i) {
        uint32_t bit = n >> 1;
        while ((j & bit) != 0u) {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if (i < j) {
            std::swap(re[i], re[j]);
            std::swap(im[i], im[j]);
        }
    }
}

void fft_stages_scalar(float* re, float* im, uint32_t n) noexcept {
    for (uint32_t len = 2u; len <= n; len <<= 1) {
        const uint32_t half  = len >> 1;
        const double   theta = -kTwoPi / static_cast<double>(len);
        for (uint32_t i = 0; i < n; i += len) {
            for (uint32_t j = 0; j < half; ++j) {
                const double ang = theta * static_cast<double>(j);
                const float  wr  = static_cast<float>(std::cos(ang));
                const float  wi  = static_cast<float>(std::sin(ang));

                const uint32_t i0 = i + j;
                const uint32_t i1 = i0 + half;
                const float    ur = re[i0];
                const float    ui = im[i0];
                const float    vr = wr * re[i1] - wi * im[i1];
                const float    vi = wr * im[i1] + wi * re[i1];

                re[i0] = ur + vr;
                im[i0] = ui + vi;
                re[i1] = ur - vr;
                im[i1] = ui - vi;
            }
        }
    }
}

#if CYBER_LLAMA_PHYS_X86_64 && (defined(__GNUC__) || defined(__clang__))
__attribute__((noinline, target("avx2,fma")))
void fft_stages_avx2(float* re, float* im, uint32_t n) noexcept {
    for (uint32_t len = 2u; len <= n; len <<= 1) {
        const uint32_t half  = len >> 1;
        const double   theta = -kTwoPi / static_cast<double>(len);

        if (half >= 8u) {
            for (uint32_t i = 0; i < n; i += len) {
                uint32_t j = 0;
                for (; j + 8u <= half; j += 8u) {
                    float wr_arr[8];
                    float wi_arr[8];
                    for (uint32_t k = 0; k < 8u; ++k) {
                        const double ang = theta * static_cast<double>(j + k);
                        wr_arr[k] = static_cast<float>(std::cos(ang));
                        wi_arr[k] = static_cast<float>(std::sin(ang));
                    }
                    const __m256 v_wr = _mm256_loadu_ps(wr_arr);
                    const __m256 v_wi = _mm256_loadu_ps(wi_arr);

                    const uint32_t i0 = i + j;
                    const uint32_t i1 = i0 + half;

                    const __m256 ur = _mm256_loadu_ps(re + i0);
                    const __m256 ui = _mm256_loadu_ps(im + i0);
                    const __m256 tr = _mm256_loadu_ps(re + i1);
                    const __m256 ti = _mm256_loadu_ps(im + i1);

                    // v = w * t
                    const __m256 vr = _mm256_fmsub_ps(v_wr, tr, _mm256_mul_ps(v_wi, ti));
                    const __m256 vi = _mm256_fmadd_ps(v_wr, ti, _mm256_mul_ps(v_wi, tr));

                    _mm256_storeu_ps(re + i0, _mm256_add_ps(ur, vr));
                    _mm256_storeu_ps(im + i0, _mm256_add_ps(ui, vi));
                    _mm256_storeu_ps(re + i1, _mm256_sub_ps(ur, vr));
                    _mm256_storeu_ps(im + i1, _mm256_sub_ps(ui, vi));
                }
                for (; j < half; ++j) {
                    const double ang = theta * static_cast<double>(j);
                    const float  wr  = static_cast<float>(std::cos(ang));
                    const float  wi  = static_cast<float>(std::sin(ang));
                    const uint32_t i0 = i + j;
                    const uint32_t i1 = i0 + half;
                    const float    ur = re[i0];
                    const float    ui = im[i0];
                    const float    vr = wr * re[i1] - wi * im[i1];
                    const float    vi = wr * im[i1] + wi * re[i1];
                    re[i0] = ur + vr;
                    im[i0] = ui + vi;
                    re[i1] = ur - vr;
                    im[i1] = ui - vi;
                }
            }
        } else if (half == 4u && n >= 16u) {
            // Pair two consecutive len=8 butterflies into one 8-wide __m256.
            float wr_arr[4];
            float wi_arr[4];
            for (uint32_t k = 0; k < 4u; ++k) {
                const double ang = theta * static_cast<double>(k);
                wr_arr[k] = static_cast<float>(std::cos(ang));
                wi_arr[k] = static_cast<float>(std::sin(ang));
            }
            const __m128 wr4 = _mm_loadu_ps(wr_arr);
            const __m128 wi4 = _mm_loadu_ps(wi_arr);
            const __m256 v_wr = _mm256_insertf128_ps(_mm256_castps128_ps256(wr4), wr4, 1);
            const __m256 v_wi = _mm256_insertf128_ps(_mm256_castps128_ps256(wi4), wi4, 1);

            for (uint32_t i = 0; i < n; i += 16u) {
                const __m256 ur = _mm256_insertf128_ps(
                    _mm256_castps128_ps256(_mm_loadu_ps(re + i)),
                    _mm_loadu_ps(re + i + 8u), 1);
                const __m256 ui = _mm256_insertf128_ps(
                    _mm256_castps128_ps256(_mm_loadu_ps(im + i)),
                    _mm_loadu_ps(im + i + 8u), 1);
                const __m256 tr = _mm256_insertf128_ps(
                    _mm256_castps128_ps256(_mm_loadu_ps(re + i + 4u)),
                    _mm_loadu_ps(re + i + 12u), 1);
                const __m256 ti = _mm256_insertf128_ps(
                    _mm256_castps128_ps256(_mm_loadu_ps(im + i + 4u)),
                    _mm_loadu_ps(im + i + 12u), 1);

                const __m256 vr = _mm256_fmsub_ps(v_wr, tr, _mm256_mul_ps(v_wi, ti));
                const __m256 vi = _mm256_fmadd_ps(v_wr, ti, _mm256_mul_ps(v_wi, tr));

                const __m256 out0_r = _mm256_add_ps(ur, vr);
                const __m256 out0_i = _mm256_add_ps(ui, vi);
                const __m256 out1_r = _mm256_sub_ps(ur, vr);
                const __m256 out1_i = _mm256_sub_ps(ui, vi);

                _mm_storeu_ps(re + i,       _mm256_castps256_ps128(out0_r));
                _mm_storeu_ps(re + i + 8u,  _mm256_extractf128_ps(out0_r, 1));
                _mm_storeu_ps(im + i,       _mm256_castps256_ps128(out0_i));
                _mm_storeu_ps(im + i + 8u,  _mm256_extractf128_ps(out0_i, 1));

                _mm_storeu_ps(re + i + 4u,  _mm256_castps256_ps128(out1_r));
                _mm_storeu_ps(re + i + 12u, _mm256_extractf128_ps(out1_r, 1));
                _mm_storeu_ps(im + i + 4u,  _mm256_castps256_ps128(out1_i));
                _mm_storeu_ps(im + i + 12u, _mm256_extractf128_ps(out1_i, 1));
            }
        } else {
            for (uint32_t i = 0; i < n; i += len) {
                for (uint32_t j = 0; j < half; ++j) {
                    const double ang = theta * static_cast<double>(j);
                    const float  wr  = static_cast<float>(std::cos(ang));
                    const float  wi  = static_cast<float>(std::sin(ang));
                    const uint32_t i0 = i + j;
                    const uint32_t i1 = i0 + half;
                    const float    ur = re[i0];
                    const float    ui = im[i0];
                    const float    vr = wr * re[i1] - wi * im[i1];
                    const float    vi = wr * im[i1] + wi * re[i1];
                    re[i0] = ur + vr;
                    im[i0] = ui + vi;
                    re[i1] = ur - vr;
                    im[i1] = ui - vi;
                }
            }
        }
    }
}
#endif

} // namespace

// ===========================================================================
// Public API
// ===========================================================================

DispatchStats dispatch_stats() noexcept {
    return {
        g_avx2_calls.load(std::memory_order_relaxed),
        g_scalar_calls.load(std::memory_order_relaxed),
        detect_avx2_fma()
    };
}

void reset_dispatch_stats() noexcept {
    g_avx2_calls.store(0, std::memory_order_relaxed);
    g_scalar_calls.store(0, std::memory_order_relaxed);
}

int32_t relax_syntergic_field(
    float*           phi,
    const float*     source,
    uint32_t         rows,
    uint32_t         cols,
    float            coupling,
    float            step,
    uint32_t         max_iters,
    SyntergicResult* out,
    bool             force_scalar) {
    if (phi == nullptr || source == nullptr) {
        return -1;
    }
    if (rows == 0u || cols == 0u || coupling < 0.0f || step <= 0.0f) {
        return -2;
    }
    if (!std::isfinite(coupling) || !std::isfinite(step)) {
        return -3;
    }
    if (static_cast<size_t>(rows) > (std::numeric_limits<size_t>::max() / cols)) {
        return -2;
    }
    const size_t total = static_cast<size_t>(rows) * static_cast<size_t>(cols);
    if (!all_finite(phi, total) || !all_finite(source, total)) {
        return -3;
    }

    std::vector<float> grad;
    std::vector<float> candidate;
    try {
        grad.resize(total, 0.0f);
        candidate.resize(total, 0.0f);
    } catch (const std::bad_alloc&) {
        return -4;
    }

    const bool use_avx2 = should_use_avx2(force_scalar);
    record_dispatch(use_avx2);

    auto eval_eg = [&](const float* field, float* g, double* gnorm_sq) noexcept -> double {
#if CYBER_LLAMA_PHYS_X86_64 && (defined(__GNUC__) || defined(__clang__))
        if (use_avx2) {
            return syntergic_energy_and_grad_avx2(field, source, g, rows, cols, coupling, gnorm_sq);
        }
#endif
        return syntergic_energy_and_grad_scalar(field, source, g, rows, cols, coupling, gnorm_sq);
    };

    auto apply_step = [&](const float* cur, const float* g, float* dst, float s) noexcept {
#if CYBER_LLAMA_PHYS_X86_64 && (defined(__GNUC__) || defined(__clang__))
        if (use_avx2) {
            syntergic_step_avx2(cur, g, dst, total, s);
            return;
        }
#endif
        syntergic_step_scalar(cur, g, dst, total, s);
    };

    double gnorm_sq = 0.0;
    const double energy_before = eval_eg(phi, grad.data(), &gnorm_sq);
    const double initial_gnorm = std::sqrt(gnorm_sq);

    double   energy_cur = energy_before;
    double   gnorm_cur  = initial_gnorm;
    uint32_t iters_run  = 0u;
    float    cur_step   = step;

    for (uint32_t it = 0u; it < max_iters; ++it) {
        if (gnorm_cur <= 1e-12) {
            break;
        }

        bool accepted = false;
        float trial_step = cur_step;
        for (int ls = 0; ls < 16; ++ls) {
            apply_step(phi, grad.data(), candidate.data(), trial_step);
            const double trial_e = eval_eg(candidate.data(), nullptr, nullptr);
            if (std::isfinite(trial_e) && trial_e <= energy_cur) {
                std::copy(candidate.begin(), candidate.end(), phi);
                energy_cur = eval_eg(phi, grad.data(), &gnorm_sq);
                gnorm_cur  = std::sqrt(gnorm_sq);
                ++iters_run;
                accepted = true;
                break;
            }
            trial_step *= 0.5f;
        }
        if (!accepted) {
            break;
        }
        cur_step = trial_step;
    }

    double contraction = 1.0;
    if (initial_gnorm <= 1e-12) {
        contraction = 0.0;
    } else if (iters_run > 0u) {
        const double ratio = gnorm_cur / initial_gnorm;
        contraction = (ratio <= 0.0)
            ? 0.0
            : std::pow(ratio, 1.0 / static_cast<double>(iters_run));
    }

    if (out != nullptr) {
        out->energy_before   = energy_before;
        out->energy_after    = energy_cur;
        out->final_grad_norm = gnorm_cur;
        out->contraction_rho = contraction;
        out->iters_run       = iters_run;
    }
    return 0;
}

Ghrr4x4 ghrr_identity() noexcept {
    Ghrr4x4 id{};
    id.re[0]  = 1.0f;
    id.re[5]  = 1.0f;
    id.re[10] = 1.0f;
    id.re[15] = 1.0f;
    return id;
}

Ghrr4x4 ghrr_dagger(const Ghrr4x4& m) noexcept {
    Ghrr4x4 out{};
    for (int r = 0; r < 4; ++r) {
        for (int c = 0; c < 4; ++c) {
            out.re[r * 4 + c] =  m.re[c * 4 + r];
            out.im[r * 4 + c] = -m.im[c * 4 + r];
        }
    }
    return out;
}

Ghrr4x4 ghrr_from_angles(const float angles[4], float mix) noexcept {
    if (angles == nullptr) {
        return ghrr_identity();
    }
    Ghrr4x4 u{};
    for (int k = 0; k < 4; ++k) {
        u.re[k * 4 + k] = std::cos(angles[k]);
        u.im[k * 4 + k] = std::sin(angles[k]);
    }
    // Cascade of exact complex Givens rotations yields a genuine non-diagonal
    // unitary U(4) matrix that fails to commute across distinct angle vectors.
    apply_givens_left(u, 0, 1, mix,         angles[0] - angles[1]);
    apply_givens_left(u, 1, 2, mix * 0.80f, angles[1] - angles[2]);
    apply_givens_left(u, 2, 3, mix * 0.65f, angles[2] - angles[3]);
    apply_givens_left(u, 0, 3, mix * 0.45f, angles[3] - angles[0]);
    return u;
}

Ghrr4x4 ghrr_bind(const Ghrr4x4& a, const Ghrr4x4& b, bool force_scalar) noexcept {
    const bool use_avx2 = should_use_avx2(force_scalar);
    record_dispatch(use_avx2);
#if CYBER_LLAMA_PHYS_X86_64 && (defined(__GNUC__) || defined(__clang__))
    if (use_avx2) {
        return ghrr_mul_avx2(a, b);
    }
#endif
    return ghrr_mul_scalar(a, b);
}

Ghrr4x4 ghrr_unbind(const Ghrr4x4& bound, const Ghrr4x4& b, bool force_scalar) noexcept {
    return ghrr_bind(bound, ghrr_dagger(b), force_scalar);
}

double ghrr_frobenius_diff(const Ghrr4x4& a, const Ghrr4x4& b) noexcept {
    double sum = 0.0;
    for (int i = 0; i < 16; ++i) {
        const double dr = static_cast<double>(a.re[i]) - static_cast<double>(b.re[i]);
        const double di = static_cast<double>(a.im[i]) - static_cast<double>(b.im[i]);
        sum += dr * dr + di * di;
    }
    return std::sqrt(sum);
}

int32_t wilson_plaquette_score(
    const float* u1,
    const float* u2,
    const float* u3,
    const float* u4,
    int32_t      n_edges,
    double*      out_holonomy_trace,
    double*      out_contradiction_defect,
    bool         force_scalar) {
    if (u1 == nullptr || u2 == nullptr || u3 == nullptr || u4 == nullptr ||
        out_holonomy_trace == nullptr || out_contradiction_defect == nullptr) {
        return -1;
    }
    if (n_edges <= 0) {
        return -2;
    }

    const bool is_u4_mode   = (n_edges % 32 == 0);
    const bool is_quat_mode = (!is_u4_mode) && (n_edges % 4 == 0);
    if (!is_u4_mode && !is_quat_mode) {
        return -2;
    }

    const size_t count = static_cast<size_t>(n_edges);
    if (!all_finite(u1, count) || !all_finite(u2, count) ||
        !all_finite(u3, count) || !all_finite(u4, count)) {
        return -3;
    }

    const bool use_avx2 = should_use_avx2(force_scalar);

    if (is_u4_mode) {
        const int32_t n_plaq = n_edges / 32;
        double sum_trace  = 0.0;
        double sum_defect = 0.0;
        record_dispatch(use_avx2);

        for (int32_t p = 0; p < n_plaq; ++p) {
            const int32_t off = p * 32;
            const Ghrr4x4 m1  = load_ghrr_packed(u1 + off);
            const Ghrr4x4 m2  = load_ghrr_packed(u2 + off);
            const Ghrr4x4 m3d = ghrr_dagger(load_ghrr_packed(u3 + off));
            const Ghrr4x4 m4d = ghrr_dagger(load_ghrr_packed(u4 + off));

            Ghrr4x4 m12{};
            Ghrr4x4 m34d{};
            Ghrr4x4 mloop{};
#if CYBER_LLAMA_PHYS_X86_64 && (defined(__GNUC__) || defined(__clang__))
            if (use_avx2) {
                m12   = ghrr_mul_avx2(m1, m2);
                m34d  = ghrr_mul_avx2(m3d, m4d);
                mloop = ghrr_mul_avx2(m12, m34d);
            } else
#endif
            {
                m12   = ghrr_mul_scalar(m1, m2);
                m34d  = ghrr_mul_scalar(m3d, m4d);
                mloop = ghrr_mul_scalar(m12, m34d);
            }

            const double tr_re =
                static_cast<double>(mloop.re[0]) +
                static_cast<double>(mloop.re[5]) +
                static_cast<double>(mloop.re[10]) +
                static_cast<double>(mloop.re[15]);
            const double h = std::clamp(0.25 * tr_re, -1.0, 1.0);
            sum_trace  += h;
            sum_defect += (1.0 - h);
        }

        const double inv_n = 1.0 / static_cast<double>(n_plaq);
        *out_holonomy_trace       = sum_trace * inv_n;
        *out_contradiction_defect = sum_defect * inv_n;
        return 0;
    }

    // SU(2) quaternion mode (n_edges % 4 == 0)
    const int32_t n_plaq = n_edges / 4;
    record_dispatch(use_avx2);
#if CYBER_LLAMA_PHYS_X86_64 && (defined(__GNUC__) || defined(__clang__))
    if (use_avx2) {
        return wilson_quat_avx2(
            u1, u2, u3, u4, n_plaq, out_holonomy_trace, out_contradiction_defect);
    }
#endif
    return wilson_quat_scalar(
        u1, u2, u3, u4, n_plaq, out_holonomy_trace, out_contradiction_defect);
}

int32_t radix2_fft(
    float*   re,
    float*   im,
    uint32_t n,
    bool     force_scalar) {
    if (re == nullptr || im == nullptr) {
        return -1;
    }
    if (!is_power_of_two(n)) {
        return -2;
    }
    if (!all_finite(re, n) || !all_finite(im, n)) {
        return -3;
    }

    fft_bit_reverse(re, im, n);

    const bool use_avx2 = should_use_avx2(force_scalar);
    record_dispatch(use_avx2);
#if CYBER_LLAMA_PHYS_X86_64 && (defined(__GNUC__) || defined(__clang__))
    if (use_avx2) {
        fft_stages_avx2(re, im, n);
        return 0;
    }
#endif
    fft_stages_scalar(re, im, n);
    return 0;
}

int32_t wiener_spectral_flatness(
    const float* samples,
    uint32_t     n,
    double*      out_flatness,
    bool         force_scalar) {
    if (samples == nullptr || out_flatness == nullptr) {
        return -1;
    }
    if (!is_power_of_two(n)) {
        return -2;
    }
    if (!all_finite(samples, n)) {
        return -3;
    }

    std::vector<float> re;
    std::vector<float> im;
    try {
        re.assign(samples, samples + n);
        im.assign(n, 0.0f);
    } catch (const std::bad_alloc&) {
        return -4;
    }

    const int32_t rc = radix2_fft(re.data(), im.data(), n, force_scalar);
    if (rc != 0) {
        return rc;
    }

    const uint32_t bins = (n >> 1) + 1u;
    std::vector<double> power;
    try {
        power.resize(bins, 0.0);
    } catch (const std::bad_alloc&) {
        return -4;
    }

    double sum_power = 0.0;
    for (uint32_t k = 0; k < bins; ++k) {
        const double rr = static_cast<double>(re[k]);
        const double ii = static_cast<double>(im[k]);
        const double p  = rr * rr + ii * ii;
        power[k] = p;
        sum_power += p;
    }

    const double arith_mean = sum_power / static_cast<double>(bins);
    if (!std::isfinite(arith_mean) || arith_mean <= 0.0) {
        *out_flatness = 0.0;
        return 0;
    }

    // Scale-invariant relative floor keeps pure tones near 0 without log(0).
    const double eps = arith_mean * 1e-18;
    double log_sum = 0.0;
    for (uint32_t k = 0; k < bins; ++k) {
        log_sum += std::log(std::max(power[k], eps));
    }

    const double geom_mean = std::exp(log_sum / static_cast<double>(bins));
    *out_flatness = std::clamp(geom_mean / arith_mean, 0.0, 1.0);
    return 0;
}

} // namespace cyber_llama::physics
