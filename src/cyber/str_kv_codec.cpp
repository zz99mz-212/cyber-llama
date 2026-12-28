// SPDX-License-Identifier: MIT
// Provenance-Declaration: cyber-llama fork addition (commit 128a487c7, module str_kv_codec; rights MIT-llama-fork; base LICENSE MIT, NOTICE.cyber.md).
// Origin: original-invention (Plan 50 STR-KV adaptive spectral-tensor residual codec design).
// Clean-room: authored for cyber-llama from published algorithms, standard mathematics, public specifications and concept-level design notes; no third-party or sibling-repository code copied (NOTICE.cyber.md section 2).
// Provenance note: author declaration observed on disk; not an independent legal attestation.
// STR-KV: Adaptive Spectral-Tensor Residual KV codec core (STRK v1).
//
// Clean-room, deterministic, classical CPU implementation. See
// include/cyber_llama/str_kv_codec.hpp for the full design and wire format.
// No quantum algorithm, quantum speedup, GPU or hardware claim is made.

#include "cyber_llama/str_kv_codec.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <tuple>
#include <utility>

#include "cyber_llama/kv_mixed_precision_codec.hpp"
#include "cyber_llama/kv_quant_ladder.hpp"
#include "cyber_llama/kv_rot_entropy_codec.hpp"
#include "cyber_llama/kv_tensor_train_codec.hpp"
#include "cyber_llama/spectral_kernels.hpp"

namespace cyber_llama {
namespace strkv {

namespace sk  = cyber_llama::spectral_kernels;
namespace kvq = cyber_llama::kvquant;
namespace kvmp_ns = cyber_llama::kvmp;
namespace kvre = cyber_llama::kvrotent;
namespace kvtt = cyber_llama::kvtensor;

// -----------------------------------------------------------------------------
// Status / honesty
// -----------------------------------------------------------------------------

const char * str_kv_status_reason(StrKvStatus status) noexcept {
    switch (status) {
        case StrKvStatus::Ok:                       return "OK";
        case StrKvStatus::InvalidArgument:          return "NODATA:invalid-argument";
        case StrKvStatus::InvalidConfig:            return "NODATA:invalid-config";
        case StrKvStatus::EmptyInput:               return "NODATA:empty-input";
        case StrKvStatus::ShapeMismatch:            return "NODATA:shape-mismatch";
        case StrKvStatus::ShapeOverflow:            return "RED:shape-overflow";
        case StrKvStatus::NonFiniteInput:           return "RED:non-finite-input";
        case StrKvStatus::LimitExceeded:            return "NODATA:limit-exceeded";
        case StrKvStatus::ErrorBudgetUnsatisfiable: return "NODATA:kv-certificate-unsatisfiable";
        case StrKvStatus::ByteBudgetUnsatisfiable:  return "NODATA:byte-budget-unsatisfiable";
        case StrKvStatus::CertificateViolation:     return "RED:certificate-violation";
        case StrKvStatus::NoGain:                   return "NODATA:kv-codec-no-gain";
        case StrKvStatus::TruncatedWire:            return "RED:truncated-wire";
        case StrKvStatus::BadMagic:                 return "RED:bad-magic";
        case StrKvStatus::UnsupportedVersion:       return "RED:unsupported-version";
        case StrKvStatus::MalformedHeader:          return "RED:malformed-header";
        case StrKvStatus::BlockTableInvalid:        return "RED:block-table-invalid";
        case StrKvStatus::ChecksumMismatch:         return "RED:checksum-mismatch";
        case StrKvStatus::ShaMismatch:              return "RED:sha-mismatch";
        case StrKvStatus::MalformedPayload:         return "RED:malformed-payload";
        case StrKvStatus::NonCanonical:             return "RED:non-canonical";
        case StrKvStatus::DecodeNonFinite:          return "RED:decode-non-finite";
        case StrKvStatus::DecodeOverflow:           return "RED:decode-overflow";
        case StrKvStatus::BasisAbsent:              return "NODATA:kv-basis-absent";
        case StrKvStatus::BasisMismatch:            return "RED:basis-mismatch";
        case StrKvStatus::TrailingBytes:            return "RED:trailing-bytes";
        case StrKvStatus::ResidualInvalid:          return "RED:residual-invalid";
    }
    return "RED:unknown-status";
}

const char * str_kv_status_reason(int32_t rc) noexcept {
    return str_kv_status_reason(static_cast<StrKvStatus>(rc));
}

const char * str_kv_execution_class() noexcept {
    return "CLASSICAL-CPU:spectral-tensor-residual-kv";
}

const char * str_kv_claim_notice() noexcept {
    return "classical CPU numerical codec; synthetic fixtures are proof obligations, "
           "not model-quality claims; no quantum speedup or hardware claim";
}

// -----------------------------------------------------------------------------
// Hash primitives
// -----------------------------------------------------------------------------

uint64_t str_kv_fnv1a64(const uint8_t * data, size_t len) noexcept {
    return kvtt::kv_tensor_fnv1a64(data, len);
}

void str_kv_sha256(const uint8_t * data, size_t len, uint8_t out[32]) {
    kvtt::kv_tensor_sha256(data, len, out);
}

std::string str_kv_sha256_hex(const void * data, size_t len) {
    uint8_t digest[32];
    str_kv_sha256(static_cast<const uint8_t *>(data), len, digest);
    return kvtt::kv_tensor_digest_hex(digest);
}

// -----------------------------------------------------------------------------
// Enumerations
// -----------------------------------------------------------------------------

const char * str_kv_kind_name(StrKvKind kind) noexcept {
    switch (kind) {
        case StrKvKind::Key:   return "K";
        case StrKvKind::Value: return "V";
    }
    return "?";
}

const char * str_kv_transform_name(StrKvTransform tx) noexcept {
    switch (tx) {
        case StrKvTransform::Identity:     return "identity";
        case StrKvTransform::Hadamard:     return "hadamard";
        case StrKvTransform::Dct2Tokens:   return "dct2_tokens";
        case StrKvTransform::HadamardDct2: return "hadamard_dct2";
        case StrKvTransform::PcaBasis:     return "pca_basis";
    }
    return "?";
}

const char * str_kv_base_kind_name(StrKvBaseKind kind) noexcept {
    switch (kind) {
        case StrKvBaseKind::None:          return "none";
        case StrKvBaseKind::MatrixLowRank: return "matrix_low_rank";
        case StrKvBaseKind::Tt3D:          return "tt_3d";
    }
    return "?";
}

const char * str_kv_residual_codec_name(StrKvResidualCodec codec) noexcept {
    switch (codec) {
        case StrKvResidualCodec::None: return "none";
        case StrKvResidualCodec::Kvql: return "kvql";
        case StrKvResidualCodec::Kvmp: return "kvmp";
        case StrKvResidualCodec::Kvre: return "kvre";
    }
    return "?";
}

const char * str_kv_block_kind_name(StrKvBlockKind kind) noexcept {
    switch (kind) {
        case StrKvBlockKind::Compressed:    return "compressed";
        case StrKvBlockKind::SparseOutlier: return "sparse_outlier";
        case StrKvBlockKind::Raw:           return "raw";
    }
    return "?";
}

const char * str_kv_anchor_policy_name(StrKvAnchorPolicy policy) noexcept {
    switch (policy) {
        case StrKvAnchorPolicy::ProtectFinal: return "protect_final";
        case StrKvAnchorPolicy::Uniform:      return "uniform";
        case StrKvAnchorPolicy::Off:          return "off";
    }
    return "?";
}

// -----------------------------------------------------------------------------
// Internal helpers
// -----------------------------------------------------------------------------

namespace {

constexpr double kTiny = 1e-30;

bool finite_float(float x) { return std::isfinite(x); }

bool mul_ok(uint64_t a, uint64_t b, uint64_t & out) {
    if (a != 0 && b > std::numeric_limits<uint64_t>::max() / a) return false;
    out = a * b;
    return true;
}

bool is_pow2(uint32_t x) { return x != 0 && (x & (x - 1)) == 0; }

// Bounded-work guard for the one-sided Jacobi SVD. Cost per sweep is roughly
// (min(m,n)^2 / 2) pairs times max(m,n) element updates; a block large enough
// to make that huge is skipped for the TT / matrix base search (the zero base
// plus residual quantizer and the exact raw fallback remain available). The
// tensor-reconstruction helper additionally caps dense elements at
// kKvTensorMaxElements, so larger bases could never be reconstructed anyway.
constexpr uint64_t kMaxJacobiWork = 2000000000ull; // ~2e9 inner updates

bool jacobi_affordable(uint32_t m, uint32_t n, uint32_t sweeps) {
    if (m == 0 || n == 0) return false;
    const uint64_t mn = std::min(m, n);
    const uint64_t mx = std::max(m, n);
    const uint64_t per_sweep = (mn * mn / 2 + 1) * mx * 4; // 4 = mul/add per element
    return per_sweep <= kMaxJacobiWork / std::max<uint32_t>(1, sweeps);
}

bool all_zero(const uint8_t * p, size_t n) {
    for (size_t i = 0; i < n; ++i) if (p[i] != 0) return false;
    return true;
}

// ---- little-endian writers -------------------------------------------------

void put_u8(std::vector<uint8_t> & b, uint8_t v) { b.push_back(v); }
void put_u32(std::vector<uint8_t> & b, uint32_t v) {
    for (int i = 0; i < 4; ++i) b.push_back(static_cast<uint8_t>((v >> (8 * i)) & 0xFFu));
}
void put_f32(std::vector<uint8_t> & b, float v) {
    uint32_t u = 0;
    std::memcpy(&u, &v, sizeof(u));
    put_u32(b, u);
}

// ---- little-endian readers -------------------------------------------------

uint16_t read_u16(const uint8_t * p) {
    return static_cast<uint16_t>(p[0]) | static_cast<uint16_t>(p[1]) << 8;
}
uint32_t read_u32(const uint8_t * p) {
    return static_cast<uint32_t>(p[0]) |
           (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) |
           (static_cast<uint32_t>(p[3]) << 24);
}
uint64_t read_u64(const uint8_t * p) {
    uint64_t v = 0;
    for (int i = 7; i >= 0; --i) v = (v << 8) | static_cast<uint64_t>(p[i]);
    return v;
}
float read_f32(const uint8_t * p) {
    const uint32_t u = read_u32(p);
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

struct ByteReader {
    const uint8_t * p = nullptr;
    size_t len = 0;
    size_t off = 0;
    bool ok = true;

    bool need(size_t n) {
        if (!ok) return false;
        if (n > len - off) { ok = false; return false; }
        return true;
    }
    uint8_t u8() {
        if (!need(1)) return 0;
        return p[off++];
    }
    uint16_t u16() {
        if (!need(2)) return 0;
        const uint16_t v = read_u16(p + off);
        off += 2;
        return v;
    }
    uint32_t u32() {
        if (!need(4)) return 0;
        const uint32_t v = read_u32(p + off);
        off += 4;
        return v;
    }
    float f32() {
        if (!need(4)) return 0.0f;
        const float v = read_f32(p + off);
        off += 4;
        return v;
    }
    size_t remaining() const { return ok ? len - off : 0; }
};

// ---- vector math -----------------------------------------------------------

double l2_norm(const std::vector<float> & v) {
    double s = 0.0;
    for (float x : v) s += static_cast<double>(x) * static_cast<double>(x);
    return std::sqrt(s);
}

double l2_diff_norm(const std::vector<float> & a, const std::vector<float> & b) {
    double s = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        const double d = static_cast<double>(a[i]) - static_cast<double>(b[i]);
        s += d * d;
    }
    return std::sqrt(s);
}

bool all_finite(const std::vector<float> & v) {
    for (float x : v) if (!std::isfinite(x)) return false;
    return true;
}

bool cert_holds(double measured, double cert, double slack) {
    // Absolute floor covers f32 storage rounding of the certificate fields.
    return measured <= cert * (1.0 + slack) + 1e-7;
}

// ---- Jacobi SVD ------------------------------------------------------------
//
// One-sided Jacobi on the columns of A (rows >= cols after an optional
// transpose). Deterministic cyclic pair order, fixed sweeps, no RNG.

struct SvdResult {
    uint32_t m = 0;
    uint32_t n = 0;
    uint32_t k = 0;
    std::vector<double> u;  // m x k
    std::vector<double> s;  // k, descending (ties by source column)
    std::vector<double> vt; // k x n
};

bool jacobi_svd(const std::vector<double> & a, uint32_t m, uint32_t n,
                uint32_t sweeps, double tol, SvdResult & out) {
    out = SvdResult{};
    if (m == 0 || n == 0) return false;
    if (a.size() != static_cast<size_t>(m) * n) return false;
    const bool tr = m < n;
    const uint32_t rows = tr ? n : m;
    const uint32_t cols = tr ? m : n;
    std::vector<double> w(static_cast<size_t>(rows) * cols);
    if (tr) {
        for (uint32_t i = 0; i < rows; ++i)
            for (uint32_t j = 0; j < cols; ++j)
                w[static_cast<size_t>(i) * cols + j] = a[static_cast<size_t>(j) * n + i];
    } else {
        w = a;
    }
    std::vector<double> v(static_cast<size_t>(cols) * cols, 0.0);
    for (uint32_t i = 0; i < cols; ++i) v[static_cast<size_t>(i) * cols + i] = 1.0;

    for (uint32_t sweep = 0; sweep < sweeps; ++sweep) {
        bool changed = false;
        for (uint32_t p = 0; p + 1 < cols; ++p) {
            for (uint32_t q = p + 1; q < cols; ++q) {
                double alpha = 0.0, beta = 0.0, gamma = 0.0;
                for (uint32_t i = 0; i < rows; ++i) {
                    const double x = w[static_cast<size_t>(i) * cols + p];
                    const double y = w[static_cast<size_t>(i) * cols + q];
                    alpha += x * x;
                    beta  += y * y;
                    gamma += x * y;
                }
                if (alpha <= kTiny || beta <= kTiny) continue;
                if (std::fabs(gamma) <= tol * std::sqrt(alpha) * std::sqrt(beta)) continue;
                changed = true;
                const double zeta = (beta - alpha) / (2.0 * gamma);
                const double sign = zeta >= 0.0 ? 1.0 : -1.0;
                const double t = sign / (std::fabs(zeta) + std::sqrt(1.0 + zeta * zeta));
                const double c = 1.0 / std::sqrt(1.0 + t * t);
                const double s = c * t;
                for (uint32_t i = 0; i < rows; ++i) {
                    const double x = w[static_cast<size_t>(i) * cols + p];
                    const double y = w[static_cast<size_t>(i) * cols + q];
                    w[static_cast<size_t>(i) * cols + p] = c * x - s * y;
                    w[static_cast<size_t>(i) * cols + q] = s * x + c * y;
                }
                for (uint32_t i = 0; i < cols; ++i) {
                    const double x = v[static_cast<size_t>(i) * cols + p];
                    const double y = v[static_cast<size_t>(i) * cols + q];
                    v[static_cast<size_t>(i) * cols + p] = c * x - s * y;
                    v[static_cast<size_t>(i) * cols + q] = s * x + c * y;
                }
            }
        }
        if (!changed) break;
    }

    std::vector<std::pair<double, uint32_t>> sigma(cols);
    for (uint32_t j = 0; j < cols; ++j) {
        double s2 = 0.0;
        for (uint32_t i = 0; i < rows; ++i) {
            const double x = w[static_cast<size_t>(i) * cols + j];
            s2 += x * x;
        }
        sigma[j] = {std::sqrt(s2), j};
    }
    std::stable_sort(sigma.begin(), sigma.end(),
                     [](const std::pair<double, uint32_t> & x,
                        const std::pair<double, uint32_t> & y) {
                         if (x.first != y.first) return x.first > y.first;
                         return x.second < y.second;
                     });

    out.m = m;
    out.n = n;
    out.k = cols;
    out.s.assign(cols, 0.0);
    out.u.assign(static_cast<size_t>(m) * cols, 0.0);
    out.vt.assign(static_cast<size_t>(cols) * n, 0.0);
    for (uint32_t j = 0; j < cols; ++j) {
        const double sv = sigma[j].first;
        const uint32_t src = sigma[j].second;
        out.s[j] = sv;
        if (!tr) {
            if (sv > 0.0)
                for (uint32_t i = 0; i < m; ++i)
                    out.u[static_cast<size_t>(i) * cols + j] =
                        w[static_cast<size_t>(i) * cols + src] / sv;
            for (uint32_t i = 0; i < n; ++i)
                out.vt[static_cast<size_t>(j) * n + i] = v[static_cast<size_t>(i) * cols + src];
        } else {
            for (uint32_t i = 0; i < m; ++i)
                out.u[static_cast<size_t>(i) * cols + j] = v[static_cast<size_t>(i) * cols + src];
            if (sv > 0.0)
                for (uint32_t i = 0; i < n; ++i)
                    out.vt[static_cast<size_t>(j) * n + i] =
                        w[static_cast<size_t>(i) * cols + src] / sv;
        }
    }
    return true;
}

double discarded_energy(const std::vector<double> & s, uint32_t keep) {
    double e = 0.0;
    for (size_t i = keep; i < s.size(); ++i) e += s[i] * s[i];
    return e;
}

// ---- TT / matrix base ------------------------------------------------------

struct BaseResult {
    bool ok = false;
    StrKvBaseKind kind = StrKvBaseKind::None;
    uint32_t d0 = 0, d1 = 0, d2 = 0;
    uint32_t r0 = 0, r1 = 0;
    std::vector<float> core0, core1, core2;
    std::vector<float> dense;
    double e_tt_rel = 0.0;
};

bool reconstruct_base(StrKvBaseKind kind, uint32_t d0, uint32_t d1, uint32_t d2,
                      uint32_t r0, uint32_t r1,
                      const std::vector<float> & core0,
                      const std::vector<float> & core1,
                      const std::vector<float> & core2,
                      std::vector<float> & dense) {
    kvtt::KvTensorTtCores cores;
    cores.d0 = d0;
    cores.d1 = d1;
    cores.d2 = d2;
    cores.rank0 = r0;
    cores.rank1 = kind == StrKvBaseKind::Tt3D ? r1 : 0;
    cores.core0 = core0;
    cores.core1 = core1;
    cores.core2 = kind == StrKvBaseKind::Tt3D ? core2 : std::vector<float>();
    if (kind == StrKvBaseKind::Tt3D) {
        cores.mode = kvtt::kKvTensorModeTensor3D;
        cores.core_count = 3;
    } else if (kind == StrKvBaseKind::MatrixLowRank) {
        cores.mode = kvtt::kKvTensorModeMatrix2D;
        cores.core_count = 2;
    } else {
        return false;
    }
    dense.clear();
    return kvtt::kv_tensor_reconstruct(cores, dense) == kvtt::KvTensorStatus::Ok;
}

// Builds the TT base at ranks (r0, r1) from a precomputed first unfolding SVD.
// a0 is d0 x (d1*d2). Returns false when the ranks are infeasible.
bool tt_base_from_svd(const std::vector<double> & a0, uint32_t d0, uint32_t d1,
                      uint32_t d2, uint32_t r0, uint32_t r1,
                      const SvdResult & sv0, uint32_t sweeps, double tol,
                      double norm_a, BaseResult & out) {
    out = BaseResult{};
    const uint32_t rest = d1 * d2;
    if (r0 < 1 || r0 > kStrKvMaxRank || r0 > std::min(d0, rest)) return false;
    if (r1 < 1 || r1 > kStrKvMaxRank) return false;
    if (r0 > d0 || r0 > rest) return false;
    const uint32_t rows1 = r0 * d1;
    if (r1 > std::min(rows1, d2)) return false;
    if (a0.size() != static_cast<size_t>(d0) * rest) return false;

    const double e0 = discarded_energy(sv0.s, r0);

    // C = S * Vt, truncated to r0 rows, reshaped [r0*d1, d2].
    std::vector<double> c(static_cast<size_t>(rows1) * d2);
    for (uint32_t a = 0; a < r0; ++a) {
        for (uint32_t i = 0; i < d1; ++i) {
            for (uint32_t j = 0; j < d2; ++j) {
                c[(static_cast<size_t>(a) * d1 + i) * d2 + j] =
                    sv0.s[a] * sv0.vt[static_cast<size_t>(a) * rest +
                                     static_cast<size_t>(i) * d2 + j];
            }
        }
    }
    SvdResult sv1;
    if (!jacobi_svd(c, rows1, d2, sweeps, tol, sv1)) return false;
    const double e1 = discarded_energy(sv1.s, r1);

    out.kind = StrKvBaseKind::Tt3D;
    out.d0 = d0;
    out.d1 = d1;
    out.d2 = d2;
    out.r0 = r0;
    out.r1 = r1;
    out.core0.resize(static_cast<size_t>(d0) * r0);
    for (uint32_t i = 0; i < d0; ++i)
        for (uint32_t j = 0; j < r0; ++j)
            out.core0[static_cast<size_t>(i) * r0 + j] =
                static_cast<float>(sv0.u[static_cast<size_t>(i) * sv0.k + j]);
    out.core1.resize(static_cast<size_t>(rows1) * r1);
    for (uint32_t i = 0; i < rows1; ++i)
        for (uint32_t j = 0; j < r1; ++j)
            out.core1[static_cast<size_t>(i) * r1 + j] =
                static_cast<float>(sv1.u[static_cast<size_t>(i) * sv1.k + j]);
    out.core2.resize(static_cast<size_t>(r1) * d2);
    for (uint32_t j = 0; j < r1; ++j)
        for (uint32_t i = 0; i < d2; ++i)
            out.core2[static_cast<size_t>(j) * d2 + i] =
                static_cast<float>(sv1.s[j] * sv1.vt[static_cast<size_t>(j) * d2 + i]);

    if (!reconstruct_base(out.kind, d0, d1, d2, r0, r1,
                          out.core0, out.core1, out.core2, out.dense)) {
        return false;
    }
    out.e_tt_rel = norm_a > 0.0 ? std::sqrt(e0 + e1) / norm_a : 0.0;
    out.ok = true;
    return true;
}

bool matrix_base_from_svd(const SvdResult & sv, uint32_t rows, uint32_t cols,
                          uint32_t rank, double norm_a, BaseResult & out) {
    out = BaseResult{};
    if (rank < 1 || rank > kStrKvMaxRank || rank > std::min(rows, cols)) return false;
    const double e = discarded_energy(sv.s, rank);
    out.kind = StrKvBaseKind::MatrixLowRank;
    out.d0 = rows;
    out.d1 = cols;
    out.d2 = 1;
    out.r0 = rank;
    out.r1 = 0;
    out.core0.resize(static_cast<size_t>(rows) * rank);
    for (uint32_t i = 0; i < rows; ++i)
        for (uint32_t j = 0; j < rank; ++j)
            out.core0[static_cast<size_t>(i) * rank + j] =
                static_cast<float>(sv.u[static_cast<size_t>(i) * sv.k + j] * sv.s[j]);
    out.core1.resize(static_cast<size_t>(rank) * cols);
    for (uint32_t j = 0; j < rank; ++j)
        for (uint32_t i = 0; i < cols; ++i)
            out.core1[static_cast<size_t>(j) * cols + i] =
                static_cast<float>(sv.vt[static_cast<size_t>(j) * cols + i]);
    if (!reconstruct_base(out.kind, rows, cols, 1, rank, 0,
                          out.core0, out.core1, out.core2, out.dense)) {
        return false;
    }
    out.e_tt_rel = norm_a > 0.0 ? std::sqrt(e) / norm_a : 0.0;
    out.ok = true;
    return true;
}

// Auto factor shape: [tokens, f1, f2] with f1*f2 = dim, balanced.
void auto_factor_shape(uint32_t tokens, uint32_t dim,
                       uint32_t & d0, uint32_t & d1, uint32_t & d2) {
    d0 = tokens;
    if (dim <= 1) { d1 = dim; d2 = 1; return; }
    uint32_t best1 = 1, best2 = dim;
    for (uint32_t f = 1; f <= dim; ++f) {
        if (dim % f != 0) continue;
        const uint32_t g = dim / f;
        if (g < f) break;
        if (best1 == 1 || (g - f) < (best2 - best1)) { best1 = f; best2 = g; }
    }
    d1 = best1;
    d2 = best2;
}

// ---- spectral transforms --------------------------------------------------

bool transform_applicable(StrKvTransform tx, const StrKvConfig & cfg,
                          uint32_t tokens, uint32_t dim) {
    const bool had = dim >= sk::kMinFwhtBlock && dim <= sk::kMaxFwhtBlock && is_pow2(dim);
    const bool dct = tokens >= sk::kMinDctBlock && tokens <= sk::kMaxDctBlock && is_pow2(tokens);
    switch (tx) {
        case StrKvTransform::Identity:     return true;
        case StrKvTransform::Hadamard:     return had;
        case StrKvTransform::Dct2Tokens:   return dct;
        case StrKvTransform::HadamardDct2: return had && dct;
        case StrKvTransform::PcaBasis:
            return !cfg.pca_basis.empty() &&
                   cfg.pca_basis.size() == static_cast<size_t>(dim) * dim;
    }
    return false;
}

bool hadamard_orto(const std::vector<float> & in, uint32_t tokens, uint32_t dim,
                   std::vector<float> & out) {
    out.resize(in.size());
    std::vector<float> row(dim);
    const float scale = 1.0f / std::sqrt(static_cast<float>(dim));
    for (uint32_t t = 0; t < tokens; ++t) {
        const sk::SpectralStatus st = sk::fwht(in.data() + static_cast<size_t>(t) * dim,
                                              row.data(), dim, dim, false);
        if (st != sk::SpectralStatus::Ok) return false;
        for (uint32_t j = 0; j < dim; ++j)
            out[static_cast<size_t>(t) * dim + j] = row[j] * scale;
    }
    return true;
}

bool dct_tokens(const std::vector<float> & in, uint32_t tokens, uint32_t dim,
                bool inverse, std::vector<float> & out) {
    out.assign(in.size(), 0.0f);
    std::vector<float> col(tokens), res(tokens);
    for (uint32_t j = 0; j < dim; ++j) {
        for (uint32_t t = 0; t < tokens; ++t) col[t] = in[static_cast<size_t>(t) * dim + j];
        const sk::SpectralStatus st =
            inverse ? sk::idct2(col.data(), res.data(), tokens, tokens)
                    : sk::dct2(col.data(), res.data(), tokens, tokens);
        if (st != sk::SpectralStatus::Ok) return false;
        for (uint32_t t = 0; t < tokens; ++t) out[static_cast<size_t>(t) * dim + j] = res[t];
    }
    return true;
}

bool pca_apply(const std::vector<float> & in, uint32_t tokens, uint32_t dim,
               const std::vector<float> & basis, bool inverse,
               std::vector<float> & out) {
    if (basis.size() != static_cast<size_t>(dim) * dim) return false;
    out.assign(in.size(), 0.0f);
    if (!inverse) {
        // out[t][j] = sum_i in[t][i] * basis[j][i]   (A * B^T)
        for (uint32_t t = 0; t < tokens; ++t) {
            for (uint32_t j = 0; j < dim; ++j) {
                double acc = 0.0;
                for (uint32_t i = 0; i < dim; ++i)
                    acc += static_cast<double>(in[static_cast<size_t>(t) * dim + i]) *
                           static_cast<double>(basis[static_cast<size_t>(j) * dim + i]);
                out[static_cast<size_t>(t) * dim + j] = static_cast<float>(acc);
            }
        }
    } else {
        // out[t][i] = sum_j in[t][j] * basis[j][i]   (A' * B)
        for (uint32_t t = 0; t < tokens; ++t) {
            for (uint32_t i = 0; i < dim; ++i) {
                double acc = 0.0;
                for (uint32_t j = 0; j < dim; ++j)
                    acc += static_cast<double>(in[static_cast<size_t>(t) * dim + j]) *
                           static_cast<double>(basis[static_cast<size_t>(j) * dim + i]);
                out[static_cast<size_t>(t) * dim + i] = static_cast<float>(acc);
            }
        }
    }
    return true;
}

bool apply_transform(StrKvTransform tx, const StrKvConfig & cfg,
                     const std::vector<float> & in, uint32_t tokens, uint32_t dim,
                     bool inverse, std::vector<float> & out) {
    switch (tx) {
        case StrKvTransform::Identity:
            out = in;
            return true;
        case StrKvTransform::Hadamard:
            return hadamard_orto(in, tokens, dim, out);
        case StrKvTransform::Dct2Tokens:
            return dct_tokens(in, tokens, dim, inverse, out);
        case StrKvTransform::HadamardDct2: {
            if (!inverse) {
                std::vector<float> tmp;
                if (!dct_tokens(in, tokens, dim, false, tmp)) return false;
                return hadamard_orto(tmp, tokens, dim, out);
            }
            std::vector<float> tmp;
            if (!hadamard_orto(in, tokens, dim, tmp)) return false;
            return dct_tokens(tmp, tokens, dim, true, out);
        }
        case StrKvTransform::PcaBasis:
            return pca_apply(in, tokens, dim, cfg.pca_basis, inverse, out);
    }
    return false;
}

// ---- residual quantizers --------------------------------------------------

struct ResidualEncoded {
    bool ok = false;
    StrKvResidualCodec codec = StrKvResidualCodec::None;
    uint8_t bits = 0;
    std::vector<uint8_t> wire;
    std::vector<float> decoded;
    double rel_error = 0.0;
};

bool encode_residual(StrKvResidualCodec codec, uint8_t bits,
                     const std::vector<float> & r, uint32_t tokens, uint32_t dim,
                     const StrKvConfig & cfg, ResidualEncoded & out) {
    out = ResidualEncoded{};
    out.codec = codec;
    out.bits = bits;
    if (r.empty()) return false;

    if (codec == StrKvResidualCodec::Kvql) {
        kvq::KvQuantConfig q;
        q.block_size = cfg.residual_block_size;
        q.bits = bits;
        q.mode = kvq::KvQuantMode::Symmetric;
        q.rotate = cfg.residual_rotate;
        q.lossless_raw = false;
        if (!kvq::kv_quant_config_valid(q)) return false;
        kvq::KvQuantStats qs;
        if (kvq::kv_quant_encode(r.data(), r.size(), q, out.wire, &qs) !=
            kvq::KvQuantStatus::Ok) return false;
        if (kvq::kv_quant_decode(out.wire.data(), out.wire.size(), out.decoded, &qs) !=
            kvq::KvQuantStatus::Ok) return false;
    } else if (codec == StrKvResidualCodec::Kvmp) {
        uint32_t tile = 64;
        while (tile > r.size() && tile > 8) tile >>= 1;
        if (tile < 8 || tile > 4096) return false;
        kvmp_ns::KvMpConfig m;
        m.tile_size = tile;
        m.row_width = 0;
        m.rotate = true;
        m.allow_entropy = true;
        m.allow_raw_tiles = false;
        m.allow_raw_fallback = false;
        m.max_rel_error = 1.0;
        for (uint32_t i = 0; i < kvmp_ns::kKvMpWidthLevels; ++i) m.allow_bits[i] = false;
        int level = -1;
        switch (bits) {
            case 2: level = 0; break;
            case 3: level = 1; break;
            case 4: level = 2; break;
            case 5: level = 3; break;
            case 6: level = 4; break;
            case 8: level = 5; break;
            default: break;
        }
        if (level < 0) return false;
        m.allow_bits[level] = true;
        if (!kvmp_ns::kv_mp_config_valid(m, nullptr)) return false;
        kvmp_ns::KvMpStats ms;
        if (kvmp_ns::kv_mp_encode(r.data(), r.size(), m, out.wire, &ms) !=
            kvmp_ns::KvMpStatus::Ok) return false;
        if (kvmp_ns::kv_mp_decode(out.wire.data(), out.wire.size(), out.decoded, &ms) !=
            kvmp_ns::KvMpStatus::Ok) return false;
    } else if (codec == StrKvResidualCodec::Kvre) {
        if (bits < 2 || bits > 8) return false;
        kvre::KvRotConfig rc;
        rc.block_size = 32;
        rc.quant_mode = kvre::KvRotQuantMode::Symmetric;
        rc.bit_mode = kvre::KvRotBitMode::Fixed;
        rc.bits = bits;
        rc.rotate = true;
        rc.scale_format = kvre::KvRotScaleFormat::Auto;
        rc.allow_entropy = true;
        rc.allow_outlier_split = false;
        rc.allow_raw_fallback = false;
        rc.lossless_raw = false;
        if (!kvre::kv_rot_config_valid(rc, nullptr)) return false;
        kvre::KvRotStats rs;
        if (kvre::kv_rot_encode(r.data(), tokens, dim, rc, out.wire, &rs) !=
            kvre::KvRotStatus::Ok) return false;
        uint32_t rows = 0, width = 0;
        if (kvre::kv_rot_decode(out.wire.data(), out.wire.size(), out.decoded,
                                &rows, &width, &rs) != kvre::KvRotStatus::Ok) return false;
        if (rows != tokens || width != dim) return false;
    } else {
        return false;
    }

    if (out.decoded.size() != r.size()) return false;
    const double rn = l2_norm(r);
    out.rel_error = rn > 0.0 ? l2_diff_norm(r, out.decoded) / rn : 0.0;
    out.ok = true;
    return true;
}

bool decode_residual(StrKvResidualCodec codec, const uint8_t * wire, size_t wire_len,
                     size_t expected, std::vector<float> & out) {
    out.clear();
    if (wire == nullptr || wire_len == 0) return false;
    if (codec == StrKvResidualCodec::Kvql) {
        kvq::KvQuantStats qs;
        if (kvq::kv_quant_decode(wire, wire_len, out, &qs) != kvq::KvQuantStatus::Ok) return false;
    } else if (codec == StrKvResidualCodec::Kvmp) {
        kvmp_ns::KvMpStats ms;
        if (kvmp_ns::kv_mp_decode(wire, wire_len, out, &ms) != kvmp_ns::KvMpStatus::Ok) return false;
    } else if (codec == StrKvResidualCodec::Kvre) {
        kvre::KvRotStats rs;
        uint32_t rows = 0, width = 0;
        if (kvre::kv_rot_decode(wire, wire_len, out, &rows, &width, &rs) !=
            kvre::KvRotStatus::Ok) return false;
    } else {
        return false;
    }
    return out.size() == expected;
}

// ---- candidate ------------------------------------------------------------

struct Candidate {
    StrKvTransform tx = StrKvTransform::Identity;
    StrKvBaseKind base = StrKvBaseKind::None;
    StrKvResidualCodec residual = StrKvResidualCodec::None;
    StrKvBlockKind kind = StrKvBlockKind::Compressed;
    uint32_t r0 = 0, r1 = 0;
    uint8_t bits = 0;
    uint32_t dim = 0, d0 = 0, d1 = 0, d2 = 0;
    uint32_t sparse_pairs = 0;
    double e_meas = 0.0;
    double e_tt_rel = 0.0;
    double residual_rel = 0.0;
    double cert = 0.0;
    uint32_t payload_bytes = 0;
    std::vector<float> core0, core1, core2;
    std::vector<uint8_t> residual_wire;
    std::vector<std::pair<uint32_t, float>> sparse;
    std::vector<uint8_t> payload;
};

void serialize_payload(Candidate & c) {
    std::vector<uint8_t> & out = c.payload;
    out.clear();
    put_u8(out, static_cast<uint8_t>(kStrKvSubVersion));
    put_u8(out, static_cast<uint8_t>(c.base));
    put_u8(out, static_cast<uint8_t>(c.residual));
    uint8_t flags = 0;
    if (!c.sparse.empty()) flags |= kStrKvSubFlagSparse;
    if (!c.residual_wire.empty()) flags |= kStrKvSubFlagResidual;
    put_u8(out, flags);
    put_u32(out, c.dim);
    put_u32(out, c.d0);
    put_u32(out, c.d1);
    put_u32(out, c.d2);
    put_f32(out, static_cast<float>(c.e_tt_rel));
    put_f32(out, static_cast<float>(c.residual_rel));
    put_f32(out, static_cast<float>(c.e_meas));
    put_f32(out, static_cast<float>(c.cert));
    put_u32(out, static_cast<uint32_t>(c.residual_wire.size()));
    put_u32(out, static_cast<uint32_t>(c.sparse.size()));
    for (float x : c.core0) put_f32(out, x);
    for (float x : c.core1) put_f32(out, x);
    for (float x : c.core2) put_f32(out, x);
    out.insert(out.end(), c.residual_wire.begin(), c.residual_wire.end());
    for (const auto & p : c.sparse) {
        put_u32(out, p.first);
        put_f32(out, p.second);
    }
    c.payload_bytes = static_cast<uint32_t>(out.size());
}

struct CandidateLess {
    bool operator()(const Candidate & a, const Candidate & b) const {
        if (a.payload_bytes != b.payload_bytes) return a.payload_bytes < b.payload_bytes;
        if (a.e_meas != b.e_meas) return a.e_meas < b.e_meas;
        if (a.r0 != b.r0) return a.r0 < b.r0;
        if (a.r1 != b.r1) return a.r1 < b.r1;
        if (a.bits != b.bits) return a.bits < b.bits;
        if (a.tx != b.tx) return static_cast<uint8_t>(a.tx) < static_cast<uint8_t>(b.tx);
        if (a.base != b.base) return static_cast<uint8_t>(a.base) < static_cast<uint8_t>(b.base);
        if (a.residual != b.residual)
            return static_cast<uint8_t>(a.residual) < static_cast<uint8_t>(b.residual);
        return static_cast<uint8_t>(a.kind) < static_cast<uint8_t>(b.kind);
    }
};

struct BlockFrontier {
    std::vector<Candidate> pareto;
    Candidate raw;
    bool raw_available = false;
    bool had_sparse = false;
    bool cert_violation = false;
    uint32_t evaluated = 0;
    double eps = 0.0;
    double salience = 1.0;
    StrKvDriftKey key;
    uint32_t raw_payload_bytes = 0;
};

// Appends one fully evaluated base candidate (and its residual variants).
void evaluate_base(const StrKvConfig & cfg, StrKvTransform tx,
                   const BaseResult & base, const std::vector<float> & a_tx,
                   double norm, double eps, BlockFrontier & front) {
    const uint32_t tokens = base.d0;
    const uint32_t dim = base.d1 * base.d2;
    const size_t elements = a_tx.size();
    const double slack = cfg.certificate_slack;

    auto emit = [&](Candidate c, const std::vector<float> & recon_tx) {
        ++front.evaluated;
        const double e_meas = norm > 0.0 ? l2_diff_norm(recon_tx, a_tx) / norm : 0.0;
        if (!cert_holds(e_meas, c.cert, slack)) {
            front.cert_violation = true;
            return;
        }
        if (cfg.enforce_error_budget) {
            // Admission uses the exact measured error by default; the analytic
            // certificate (e_tt + ||R_hat||) is a deliberately loose safety
            // bound kept for audit, never silently exceeded.
            const double gate =
                cfg.admission == StrKvAdmission::Certificate ? c.cert : e_meas;
            if (gate > eps * (1.0 + slack) + 1e-12) return;
        }
        c.e_meas = e_meas;
        c.dim = dim;
        c.d0 = base.d0;
        c.d1 = base.d1;
        c.d2 = base.d2;
        c.core0 = base.core0;
        c.core1 = base.core1;
        c.core2 = base.core2;
        serialize_payload(c);
        front.pareto.push_back(std::move(c));
    };

    // Base-only candidate: only when the residual is exactly zero, or when no
    // residual search is configured. Otherwise the residual stage always
    // accompanies the base (Plan 50 S7), so base-only never dominates it.
    std::vector<float> residual(elements);
    for (size_t i = 0; i < elements; ++i) residual[i] = a_tx[i] - base.dense[i];
    const double rnorm = l2_norm(residual);
    const bool residual_search =
        !cfg.residual_codecs.empty() && !cfg.residual_bit_ladder.empty();
    if (rnorm <= 0.0 || !residual_search) {
        Candidate c;
        c.tx = tx;
        c.base = base.kind;
        c.residual = StrKvResidualCodec::None;
        c.kind = StrKvBlockKind::Compressed;
        c.r0 = base.r0;
        c.r1 = base.r1;
        c.bits = 0;
        c.e_tt_rel = base.e_tt_rel;
        c.residual_rel = 0.0;
        c.cert = base.e_tt_rel + kStrKvCertFpAllowance;
        emit(std::move(c), base.dense);
    }
    if (rnorm <= 0.0) return;

    for (StrKvResidualCodec codec : cfg.residual_codecs) {
        for (uint8_t bits : cfg.residual_bit_ladder) {
            if (front.evaluated >= cfg.max_candidates) return;
            ResidualEncoded re;
            if (!encode_residual(codec, bits, residual, tokens, dim, cfg, re)) continue;
            std::vector<float> recon(elements);
            for (size_t i = 0; i < elements; ++i) recon[i] = base.dense[i] + re.decoded[i];
            Candidate c;
            c.tx = tx;
            c.base = base.kind;
            c.residual = codec;
            c.kind = StrKvBlockKind::Compressed;
            c.r0 = base.r0;
            c.r1 = base.r1;
            c.bits = bits;
            c.e_tt_rel = base.e_tt_rel;
            c.residual_rel = norm > 0.0 ? l2_norm(re.decoded) / norm : 0.0;
            c.cert = base.e_tt_rel + c.residual_rel + kStrKvCertFpAllowance;
            c.residual_wire = std::move(re.wire);
            emit(std::move(c), recon);
        }
    }

    // Sparse-outlier exception: exact top-k residual entries.
    if (cfg.allow_sparse_outlier && cfg.sparse_max_pairs > 0) {
        const uint32_t k = static_cast<uint32_t>(
            std::min<size_t>(cfg.sparse_max_pairs, residual.size()));
        std::vector<uint32_t> idx(residual.size());
        for (uint32_t i = 0; i < idx.size(); ++i) idx[i] = i;
        const auto better = [&](uint32_t x, uint32_t y) {
            const double ax = std::fabs(static_cast<double>(residual[x]));
            const double ay = std::fabs(static_cast<double>(residual[y]));
            if (ax != ay) return ax > ay;
            return x < y;
        };
        std::partial_sort(idx.begin(), idx.begin() + k, idx.end(), better);
        double pair_energy = 0.0;
        for (uint32_t i = 0; i < k; ++i)
            pair_energy += static_cast<double>(residual[idx[i]]) * residual[idx[i]];
        const double total = rnorm * rnorm;
        const double share = total > 0.0 ? pair_energy / total : 0.0;
        if (share >= cfg.outlier_tau) {
            std::vector<std::pair<uint32_t, float>> pairs;
            pairs.reserve(k);
            for (uint32_t i = 0; i < k; ++i) pairs.emplace_back(idx[i], residual[idx[i]]);
            std::sort(pairs.begin(), pairs.end(),
                      [](const std::pair<uint32_t, float> & x,
                         const std::pair<uint32_t, float> & y) { return x.first < y.first; });
            std::vector<float> recon = base.dense;
            for (const auto & p : pairs) recon[p.first] += p.second;
            Candidate c;
            c.tx = tx;
            c.base = base.kind;
            c.residual = StrKvResidualCodec::None;
            c.kind = StrKvBlockKind::SparseOutlier;
            c.r0 = base.r0;
            c.r1 = base.r1;
            c.bits = 0;
            c.e_tt_rel = base.e_tt_rel;
            c.residual_rel = norm > 0.0 ? std::sqrt(pair_energy) / norm : 0.0;
            c.cert = base.e_tt_rel + c.residual_rel + kStrKvCertFpAllowance;
            c.sparse_pairs = k;
            c.sparse = std::move(pairs);
            front.had_sparse = true;
            emit(std::move(c), recon);
        }
    }
}

// Groups rank pairs by r0 so the second unfolding SVD is computed once.
struct RankPair { uint32_t r0 = 0, r1 = 0; };

std::vector<RankPair> make_rank_pairs(const StrKvConfig & cfg,
                                      uint32_t d0, uint32_t d1, uint32_t d2) {
    std::vector<RankPair> all;
    for (uint32_t a : cfg.tt_rank_ladder) {
        for (uint32_t b : cfg.tt_rank_ladder) {
            if (a < 1 || a > kStrKvMaxRank || b < 1 || b > kStrKvMaxRank) continue;
            if (a > d0 || a > d1 * d2) continue;
            if (b > a * d1 || b > d2) continue;
            all.push_back({a, b});
        }
    }
    std::sort(all.begin(), all.end(), [](const RankPair & x, const RankPair & y) {
        const uint32_t mx = std::max(x.r0, x.r1), my = std::max(y.r0, y.r1);
        if (mx != my) return mx < my;
        const uint32_t px = x.r0 * x.r1, py = y.r0 * y.r1;
        if (px != py) return px < py;
        if (x.r0 != y.r0) return x.r0 < y.r0;
        return x.r1 < y.r1;
    });
    std::vector<RankPair> out;
    for (const RankPair & p : all) {
        bool seen = false;
        for (const RankPair & q : out) if (q.r0 == p.r0 && q.r1 == p.r1) { seen = true; break; }
        if (!seen) out.push_back(p);
        if (out.size() >= cfg.max_tt_rank_pairs) break;
    }
    return out;
}

// ---- envelope parsing -----------------------------------------------------

struct ParsedHeader {
    uint32_t flags = 0;
    uint64_t raw_bytes = 0;
    uint64_t wire_bytes = 0;
    uint32_t block_count = 0;
    uint32_t config_digest = 0;
    uint8_t raw_sha[32] = {};
    uint8_t wire_sha[32] = {};
    uint8_t basis_sha[32] = {};
};

struct TableEntry {
    uint16_t layer = 0;
    uint16_t head = 0;
    uint8_t kind = 0;
    uint8_t transform = 0;
    uint8_t rank[4] = {0, 0, 0, 0};
    uint8_t bits = 0;
    uint8_t block_kind = 0;
    uint32_t t0 = 0;
    uint32_t t_len = 0;
    uint32_t payload_off = 0;
    uint32_t payload_bytes = 0;
    uint64_t fnv = 0;
};

StrKvStatus parse_envelope(const uint8_t * wire, size_t len,
                           ParsedHeader & h, std::vector<TableEntry> & table,
                           const uint8_t *& payload, size_t & payload_len) {
    table.clear();
    payload = nullptr;
    payload_len = 0;
    if (wire == nullptr) return StrKvStatus::InvalidArgument;
    if (len < kStrKvHeaderBytes) return StrKvStatus::TruncatedWire;
    if (std::memcmp(wire, kStrKvMagic, 4) != 0) return StrKvStatus::BadMagic;
    if (read_u16(wire + kStrKvOffsetVersion) != kStrKvVersion)
        return StrKvStatus::UnsupportedVersion;
    if (read_u16(wire + kStrKvOffsetHeaderBytes) != kStrKvHeaderBytes)
        return StrKvStatus::MalformedHeader;
    h.flags = read_u32(wire + kStrKvOffsetFlags);
    if ((h.flags & ~kStrKvKnownFlags) != 0) return StrKvStatus::MalformedHeader;
    if (((h.flags & kStrKvFlagSalience) != 0) ==
        ((h.flags & kStrKvFlagUniformControl) != 0))
        return StrKvStatus::MalformedHeader;
    h.raw_bytes = read_u64(wire + kStrKvOffsetRawBytes);
    h.wire_bytes = read_u64(wire + kStrKvOffsetWireBytes);
    h.block_count = read_u32(wire + kStrKvOffsetBlockCount);
    h.config_digest = read_u32(wire + kStrKvOffsetConfigDigest);
    if (read_u32(wire + kStrKvOffsetReserved) != 0) return StrKvStatus::MalformedHeader;
    std::memcpy(h.raw_sha, wire + kStrKvOffsetRawSha, 32);
    std::memcpy(h.wire_sha, wire + kStrKvOffsetWireSha, 32);
    std::memcpy(h.basis_sha, wire + kStrKvOffsetBasisSha, 32);

    if (h.wire_bytes != len)
        return h.wire_bytes < len ? StrKvStatus::TrailingBytes : StrKvStatus::TruncatedWire;
    if (h.block_count == 0 || h.block_count > kStrKvMaxBlockCount)
        return StrKvStatus::BlockTableInvalid;
    if (h.raw_bytes == 0 || (h.raw_bytes % 4) != 0 ||
        h.raw_bytes / 4 > kStrKvMaxElements)
        return StrKvStatus::MalformedHeader;

    const bool basis_zero = all_zero(h.basis_sha, 32);
    if (((h.flags & kStrKvFlagPcaBasis) != 0) == basis_zero)
        return StrKvStatus::MalformedHeader;

    uint64_t table_bytes = 0;
    if (!mul_ok(h.block_count, kStrKvBlockEntryBytes, table_bytes))
        return StrKvStatus::BlockTableInvalid;
    if (table_bytes > len - kStrKvHeaderBytes) return StrKvStatus::TruncatedWire;
    payload_len = len - kStrKvHeaderBytes - static_cast<size_t>(table_bytes);
    payload = wire + kStrKvHeaderBytes + table_bytes;

    table.resize(h.block_count);
    uint64_t expected_off = 0;
    for (uint32_t i = 0; i < h.block_count; ++i) {
        const uint8_t * p = wire + kStrKvHeaderBytes + static_cast<size_t>(i) * kStrKvBlockEntryBytes;
        TableEntry e;
        e.layer = read_u16(p);
        e.head = read_u16(p + 2);
        e.kind = p[4];
        e.transform = p[5];
        for (int j = 0; j < 4; ++j) e.rank[j] = p[6 + j];
        e.bits = p[10];
        e.block_kind = p[11];
        e.t0 = read_u32(p + 12);
        e.t_len = read_u32(p + 16);
        e.payload_off = read_u32(p + 20);
        e.payload_bytes = read_u32(p + 24);
        e.fnv = read_u64(p + 28);

        if (e.kind > 1 || e.transform > 4 || e.block_kind > 2 || e.bits > 16)
            return StrKvStatus::BlockTableInvalid;
        if (e.rank[2] != 0 || e.rank[3] != 0) return StrKvStatus::BlockTableInvalid;
        if (e.t_len == 0 || e.t_len > kStrKvMaxTokens) return StrKvStatus::BlockTableInvalid;
        if (e.t0 > std::numeric_limits<uint32_t>::max() - e.t_len)
            return StrKvStatus::BlockTableInvalid;
        if (e.payload_bytes == 0) return StrKvStatus::BlockTableInvalid;
        if (e.payload_off != expected_off) return StrKvStatus::BlockTableInvalid;
        expected_off += e.payload_bytes;
        if (expected_off < e.payload_bytes) return StrKvStatus::BlockTableInvalid;
        if (expected_off > payload_len) return StrKvStatus::BlockTableInvalid;
        if (str_kv_fnv1a64(payload + e.payload_off, e.payload_bytes) != e.fnv)
            return StrKvStatus::ChecksumMismatch;
        table[i] = e;
    }
    if (expected_off != payload_len) return StrKvStatus::BlockTableInvalid;

    // Authenticate header (wire SHA field zeroed) + table + payload.
    std::vector<uint8_t> auth;
    auth.reserve(len);
    auth.insert(auth.end(), wire, wire + kStrKvOffsetWireSha);
    for (int i = 0; i < 32; ++i) auth.push_back(0);
    auth.insert(auth.end(), wire + kStrKvOffsetWireSha + 32, wire + len);
    uint8_t digest[32];
    str_kv_sha256(auth.data(), auth.size(), digest);
    if (std::memcmp(digest, h.wire_sha, 32) != 0) return StrKvStatus::ShaMismatch;
    return StrKvStatus::Ok;
}

double mean_salience(const float * s, uint32_t n) {
    if (s == nullptr || n == 0) return 1.0;
    double acc = 0.0;
    for (uint32_t i = 0; i < n; ++i) acc += s[i];
    return acc / n;
}

} // namespace

// -----------------------------------------------------------------------------
// Configuration
// -----------------------------------------------------------------------------

bool str_kv_config_valid(const StrKvConfig & cfg, std::string * reason) {
    auto fail = [&](const char * tag, const std::string & detail) {
        if (reason) *reason = std::string(tag) + ":" + detail;
        return false;
    };
    if (!std::isfinite(cfg.max_rel_error) || cfg.max_rel_error < 0.0 || cfg.max_rel_error > 1.0)
        return fail("NODATA", "max-rel-error");
    if (static_cast<uint8_t>(cfg.admission) > 1)
        return fail("NODATA", "admission");
    if (!std::isfinite(cfg.certificate_slack) || cfg.certificate_slack < 0.0 ||
        cfg.certificate_slack > 1e-2)
        return fail("NODATA", "certificate-slack");
    if (!std::isfinite(cfg.min_ratio) || cfg.min_ratio < 1.0)
        return fail("NODATA", "min-ratio");
    if (!std::isfinite(cfg.kv_split_k) || cfg.kv_split_k < 0.0 || cfg.kv_split_k > 1.0)
        return fail("NODATA", "kv-split");
    if (!std::isfinite(cfg.salience_clip_lo) || !std::isfinite(cfg.salience_clip_hi) ||
        cfg.salience_clip_lo <= 0.0 || cfg.salience_clip_lo > cfg.salience_clip_hi)
        return fail("NODATA", "salience-clip");
    if (cfg.sparse_max_pairs > kStrKvMaxSparsePairs)
        return fail("NODATA", "sparse-pairs");
    if (!std::isfinite(cfg.outlier_tau) || cfg.outlier_tau < 0.0 || cfg.outlier_tau > 1.0)
        return fail("NODATA", "outlier-tau");
    if (!std::isfinite(cfg.anchor_eps_divisor) || cfg.anchor_eps_divisor < 1.0)
        return fail("NODATA", "anchor-divisor");
    if (cfg.drift_enabled) {
        if (!std::isfinite(cfg.drift_band) || cfg.drift_band <= 0.0)
            return fail("NODATA", "drift-band");
        if (!std::isfinite(cfg.drift_decay) || cfg.drift_decay < 0.0 || cfg.drift_decay >= 1.0)
            return fail("NODATA", "drift-decay");
        if (cfg.drift_hysteresis < 1) return fail("NODATA", "drift-hysteresis");
    }
    if (cfg.tt_rank_ladder.empty() && cfg.allow_tt) return fail("NODATA", "tt-ladder");
    for (uint32_t r : cfg.tt_rank_ladder)
        if (r < 1 || r > kStrKvMaxRank) return fail("NODATA", "tt-rank");
    for (uint32_t r : cfg.matrix_rank_ladder)
        if (r < 1 || r > kStrKvMaxRank) return fail("NODATA", "matrix-rank");
    for (uint8_t b : cfg.residual_bit_ladder)
        if (b < 2 || b > 16) return fail("NODATA", "residual-bits");
    for (StrKvResidualCodec c : cfg.residual_codecs)
        if (static_cast<uint8_t>(c) > 3) return fail("NODATA", "residual-codec");
    if (cfg.residual_block_size < 1 || cfg.residual_block_size > 4096)
        return fail("NODATA", "residual-block");
    if (cfg.residual_rotate && !is_pow2(cfg.residual_block_size))
        return fail("NODATA", "residual-block-not-pow2");
    if (cfg.jacobi_sweeps < 1 || cfg.jacobi_sweeps > 256) return fail("NODATA", "jacobi-sweeps");
    if (!std::isfinite(cfg.jacobi_tol) || cfg.jacobi_tol <= 0.0 || cfg.jacobi_tol > 1e-3)
        return fail("NODATA", "jacobi-tol");
    if (cfg.max_candidates < 1) return fail("NODATA", "max-candidates");
    if (cfg.max_tt_rank_pairs < 1) return fail("NODATA", "max-rank-pairs");
    if ((cfg.tt_d0 == 0) != (cfg.tt_d1 == 0) || (cfg.tt_d0 == 0) != (cfg.tt_d2 == 0))
        return fail("NODATA", "tt-shape-partial");
    if (cfg.max_wire_bytes > kStrKvMaxWireBytes) return fail("NODATA", "max-wire-bytes");
    uint64_t n = cfg.pca_basis.size();
    if (n != 0) {
        const uint32_t dim = static_cast<uint32_t>(std::lround(std::sqrt(static_cast<double>(n))));
        if (static_cast<uint64_t>(dim) * dim != n) return fail("NODATA", "pca-basis-shape");
        for (float x : cfg.pca_basis) if (!std::isfinite(x)) return fail("RED", "pca-basis-nonfinite");
        // Full orthonormality audit for bounded dimensions (O(dim^3) work).
        if (dim <= 256) {
            const double tol = 2e-3;
            for (uint32_t i = 0; i < dim; ++i) {
                double norm = 0.0;
                for (uint32_t k = 0; k < dim; ++k) {
                    const double x = cfg.pca_basis[static_cast<size_t>(i) * dim + k];
                    norm += x * x;
                }
                if (std::fabs(norm - 1.0) > tol) return fail("NODATA", "pca-basis-not-orthonormal");
                for (uint32_t j = 0; j < i; ++j) {
                    double dot = 0.0;
                    for (uint32_t k = 0; k < dim; ++k)
                        dot += static_cast<double>(cfg.pca_basis[static_cast<size_t>(i) * dim + k]) *
                               static_cast<double>(cfg.pca_basis[static_cast<size_t>(j) * dim + k]);
                    if (std::fabs(dot) > tol) return fail("NODATA", "pca-basis-not-orthonormal");
                }
            }
        }
    }
    if (reason) *reason = "OK";
    return true;
}

const char * str_kv_config_reason(const StrKvConfig & cfg) noexcept {
    static thread_local std::string reason;
    reason.clear();
    str_kv_config_valid(cfg, &reason);
    return reason.c_str();
}

std::string str_kv_config_canonical(const StrKvConfig & cfg) {
    std::string out = "STRKCFG1";
    auto addi = [&](const char * name, long long v) {
        char buf[96];
        std::snprintf(buf, sizeof(buf), " %s=%lld", name, v);
        out += buf;
    };
    auto addu = [&](const char * name, unsigned long long v) {
        char buf[96];
        std::snprintf(buf, sizeof(buf), " %s=%llu", name, v);
        out += buf;
    };
    auto addd = [&](const char * name, double v) {
        char buf[128];
        std::snprintf(buf, sizeof(buf), " %s=%.17g", name, v);
        out += buf;
    };
    addi("identity", cfg.allow_identity ? 1 : 0);
    addi("hadamard", cfg.allow_hadamard ? 1 : 0);
    addi("dct", cfg.allow_dct_tokens ? 1 : 0);
    addi("combined", cfg.allow_combined ? 1 : 0);
    out += " pca=";
    out += cfg.pca_basis.empty() ? "none"
                                : str_kv_sha256_hex(cfg.pca_basis.data(),
                                                    cfg.pca_basis.size() * sizeof(float));
    addi("tt", cfg.allow_tt ? 1 : 0);
    addi("matrix", cfg.allow_matrix ? 1 : 0);
    addi("zero_base", cfg.allow_zero_base ? 1 : 0);
    out += " tt_ladder=";
    for (size_t i = 0; i < cfg.tt_rank_ladder.size(); ++i) {
        if (i) out += ",";
        out += std::to_string(cfg.tt_rank_ladder[i]);
    }
    out += " matrix_ladder=";
    for (size_t i = 0; i < cfg.matrix_rank_ladder.size(); ++i) {
        if (i) out += ",";
        out += std::to_string(cfg.matrix_rank_ladder[i]);
    }
    addu("max_rank_pairs", cfg.max_tt_rank_pairs);
    addu("tt_d0", cfg.tt_d0);
    addu("tt_d1", cfg.tt_d1);
    addu("tt_d2", cfg.tt_d2);
    addu("jacobi_sweeps", cfg.jacobi_sweeps);
    addd("jacobi_tol", cfg.jacobi_tol);
    out += " residual_codecs=";
    for (size_t i = 0; i < cfg.residual_codecs.size(); ++i) {
        if (i) out += ",";
        out += str_kv_residual_codec_name(cfg.residual_codecs[i]);
    }
    out += " residual_bits=";
    for (size_t i = 0; i < cfg.residual_bit_ladder.size(); ++i) {
        if (i) out += ",";
        out += std::to_string(cfg.residual_bit_ladder[i]);
    }
    addu("residual_block", cfg.residual_block_size);
    addi("residual_rotate", cfg.residual_rotate ? 1 : 0);
    addi("enforce_error", cfg.enforce_error_budget ? 1 : 0);
    addu("admission", static_cast<unsigned long long>(cfg.admission));
    addd("eps", cfg.max_rel_error);
    addd("cert_slack", cfg.certificate_slack);
    addd("min_ratio", cfg.min_ratio);
    addu("max_wire_bytes", cfg.max_wire_bytes);
    addu("total_byte_budget", cfg.total_byte_budget);
    addi("salience", cfg.salience_enabled ? 1 : 0);
    addd("kv_split_k", cfg.kv_split_k);
    addd("clip_lo", cfg.salience_clip_lo);
    addd("clip_hi", cfg.salience_clip_hi);
    addi("sparse", cfg.allow_sparse_outlier ? 1 : 0);
    addu("sparse_pairs", cfg.sparse_max_pairs);
    addd("outlier_tau", cfg.outlier_tau);
    addi("raw_fallback", cfg.allow_raw_fallback ? 1 : 0);
    addi("force_lossless", cfg.force_lossless ? 1 : 0);
    addu("anchor", static_cast<unsigned long long>(cfg.anchor_policy));
    addd("anchor_div", cfg.anchor_eps_divisor);
    addi("drift", cfg.drift_enabled ? 1 : 0);
    addd("drift_band", cfg.drift_band);
    addd("drift_decay", cfg.drift_decay);
    addu("drift_hyst", cfg.drift_hysteresis);
    addu("max_candidates", cfg.max_candidates);
    return out;
}

uint32_t str_kv_config_digest(const StrKvConfig & cfg) {
    const std::string canonical = str_kv_config_canonical(cfg);
    uint8_t digest[32];
    str_kv_sha256(reinterpret_cast<const uint8_t *>(canonical.data()), canonical.size(), digest);
    return (static_cast<uint32_t>(digest[0]) << 24) |
           (static_cast<uint32_t>(digest[1]) << 16) |
           (static_cast<uint32_t>(digest[2]) << 8) |
           static_cast<uint32_t>(digest[3]);
}

// -----------------------------------------------------------------------------
// Salience-weighted allocation
// -----------------------------------------------------------------------------

StrKvAllocResult str_kv_allocate(const std::vector<StrKvAllocCell> & cells,
                                 const StrKvAllocConfig & cfg) {
    StrKvAllocResult res;
    res.chosen.assign(cells.size(), 0u);
    res.uniform_control = !cfg.salience_enabled;
    if (cells.empty()) {
        res.reason = "NODATA:empty-input";
        return res;
    }
    for (const StrKvAllocCell & c : cells) {
        if (c.rungs.empty()) {
            res.reason = "NODATA:empty-rung";
            return res;
        }
    }
    // Monotonicity audit: bytes non-decreasing and error non-increasing.
    for (const StrKvAllocCell & c : cells) {
        for (size_t i = 1; i < c.rungs.size(); ++i) {
            if (c.rungs[i].bytes < c.rungs[i - 1].bytes) res.monotone = false;
            if (c.rungs[i].rel_error > c.rungs[i - 1].rel_error + 1e-15) res.monotone = false;
        }
    }
    // A non-monotone measured curve makes the allocator fall back to uniform
    // weights (Plan 50 §3.6), so the run is the uniform control arm even when
    // salience was requested. Report that honestly.
    res.uniform_control = !cfg.salience_enabled || !res.monotone;

    std::vector<size_t> k_idx, v_idx;
    for (size_t i = 0; i < cells.size(); ++i) {
        if (cells[i].kind == StrKvKind::Key) k_idx.push_back(i);
        else v_idx.push_back(i);
    }

    std::vector<double> eff_w(cells.size(), 1.0);

    const bool unconstrained = cfg.byte_budget == 0;
    const uint64_t budget = cfg.byte_budget;
    uint64_t b_k = std::numeric_limits<uint64_t>::max();
    uint64_t b_v = std::numeric_limits<uint64_t>::max();
    if (!unconstrained) {
        b_k = budget;
        b_v = 0;
        if (!k_idx.empty() && !v_idx.empty()) {
            b_k = static_cast<uint64_t>(static_cast<double>(budget) *
                                        std::min(1.0, std::max(0.0, cfg.kv_split_k)));
            b_v = budget - b_k;
        } else if (k_idx.empty()) {
            b_k = 0;
            b_v = budget;
        }
    }

    double weighted_error = 0.0;
    double lambda = 0.0;
    uint32_t upgrades = 0;

    auto allocate_side = [&](const std::vector<size_t> & idx, uint64_t side_budget,
                             uint64_t & used, bool & ok) {
        ok = true;
        used = 0;
        std::vector<double> w(idx.size(), 1.0);
        if (cfg.salience_enabled && res.monotone) {
            double sum = 0.0;
            for (size_t i = 0; i < idx.size(); ++i) {
                double s = cells[idx[i]].salience;
                if (!std::isfinite(s) || s <= 0.0) s = 1.0;
                s = std::min(cfg.clip_hi, std::max(cfg.clip_lo, s));
                w[i] = s;
                sum += s;
            }
            if (sum > 0.0) for (double & x : w) x /= sum;
        }
        for (size_t i = 0; i < idx.size(); ++i) eff_w[idx[i]] = w[i];
        for (size_t i = 0; i < idx.size(); ++i) used += cells[idx[i]].rungs[0].bytes;
        if (used > side_budget) { ok = false; return; }
        for (;;) {
            double best_score = -1.0;
            size_t best_i = idx.size();
            uint32_t best_next = 0;
            for (size_t i = 0; i < idx.size(); ++i) {
                const StrKvAllocCell & c = cells[idx[i]];
                const uint32_t cur = res.chosen[idx[i]];
                const uint32_t next = cur + 1;
                if (next >= c.rungs.size()) continue;
                if (c.rungs[next].bytes <= c.rungs[cur].bytes) continue;
                const uint64_t cost = c.rungs[next].bytes - c.rungs[cur].bytes;
                if (used > side_budget || cost > side_budget - used) continue;
                const double e0 = c.rungs[cur].rel_error;
                const double e1 = c.rungs[next].rel_error;
                const double gain = w[i] * (e0 * e0 - e1 * e1);
                if (gain <= 0.0) continue;
                const double score = gain / static_cast<double>(cost);
                bool take = false;
                if (score > best_score) {
                    take = true;
                } else if (score == best_score && best_i != idx.size()) {
                    const StrKvAllocCell & bc = cells[idx[best_i]];
                    const StrKvAllocCell & cc = c;
                    if (std::tie(cc.layer, cc.head, cc.kind, idx[i], next) <
                        std::tie(bc.layer, bc.head, bc.kind, idx[best_i], best_next)) {
                        take = true;
                    }
                }
                if (take) {
                    best_score = score;
                    best_i = i;
                    best_next = next;
                }
            }
            if (best_i == idx.size()) break;
            used += cells[idx[best_i]].rungs[best_next].bytes -
                    cells[idx[best_i]].rungs[res.chosen[idx[best_i]]].bytes;
            res.chosen[idx[best_i]] = best_next;
            ++upgrades;
            lambda = best_score;
        }
    };

    uint64_t used_k = 0, used_v = 0;
    bool ok_k = true, ok_v = true;
    allocate_side(k_idx, b_k, used_k, ok_k);
    if (!ok_k) {
        res.reason = "NODATA:byte-budget-unsatisfiable";
        return res;
    }
    const uint64_t leftover_k = b_k > used_k ? b_k - used_k : 0;
    // In unconstrained mode b_v is already UINT64_MAX; adding the leftover
    // would wrap around. Keep the saturated value instead.
    const uint64_t v_budget = unconstrained ? b_v : b_v + leftover_k;
    allocate_side(v_idx, v_budget, used_v, ok_v);
    if (!ok_v) {
        res.reason = "NODATA:byte-budget-unsatisfiable";
        return res;
    }

    res.k_bytes = used_k;
    res.v_bytes = used_v;
    res.total_bytes = used_k + used_v;
    res.upgrades = upgrades;
    res.lambda = lambda;
    for (size_t i = 0; i < cells.size(); ++i) {
        const double s = cells[i].rungs.empty() ? 0.0 : cells[i].rungs[res.chosen[i]].rel_error;
        weighted_error += eff_w[i] * s * s;
    }
    res.weighted_error = weighted_error;
    res.ok = true;
    res.reason = "OK";
    return res;
}

// -----------------------------------------------------------------------------
// Drift monitor
// -----------------------------------------------------------------------------

bool StrKvDriftKey::operator<(const StrKvDriftKey & other) const noexcept {
    if (layer != other.layer) return layer < other.layer;
    if (head != other.head) return head < other.head;
    return static_cast<uint8_t>(kind) < static_cast<uint8_t>(other.kind);
}

StrKvDriftMonitor::StrKvDriftMonitor(const StrKvDriftConfig & cfg) : cfg_(cfg) {
    if (cfg_.hysteresis < 1) cfg_.hysteresis = 1;
    if (!std::isfinite(cfg_.decay) || cfg_.decay < 0.0 || cfg_.decay >= 1.0) cfg_.decay = 0.9;
}

StrKvDriftAction StrKvDriftMonitor::observe(const StrKvDriftKey & key, double rel_error) {
    if (!cfg_.enabled || !std::isfinite(rel_error) || rel_error < 0.0)
        return StrKvDriftAction::None;
    StrKvDriftState & st = states_[key];
    if (!st.initialized) {
        st.ema = rel_error;
        st.initialized = true;
    } else {
        st.ema = cfg_.decay * st.ema + (1.0 - cfg_.decay) * rel_error;
    }
    if (st.disabled) return StrKvDriftAction::None;
    if (st.ema > cfg_.band) {
        ++st.exceed_count;
    } else {
        st.exceed_count = 0;
    }
    if (st.exceed_count >= cfg_.hysteresis) {
        st.exceed_count = 0;
        ++alarms_;
        if (!st.upgraded) {
            st.upgraded = true;
            ++upgrades_;
            return StrKvDriftAction::Upgrade;
        }
        if (!st.disabled) {
            st.disabled = true;
            ++disables_;
            return StrKvDriftAction::Disable;
        }
    }
    return StrKvDriftAction::None;
}

bool StrKvDriftMonitor::disabled(const StrKvDriftKey & key) const {
    const auto it = states_.find(key);
    return it != states_.end() && it->second.disabled;
}

StrKvDriftState StrKvDriftMonitor::state(const StrKvDriftKey & key) const {
    const auto it = states_.find(key);
    return it == states_.end() ? StrKvDriftState{} : it->second;
}

void StrKvDriftMonitor::reset() {
    states_.clear();
    alarms_ = upgrades_ = disables_ = 0;
}

// -----------------------------------------------------------------------------
// Attention proxy
// -----------------------------------------------------------------------------

StrKvAttentionProxy str_kv_attention_proxy(const float * logits_full,
                                           const float * logits_compressed,
                                           uint32_t n) {
    StrKvAttentionProxy r;
    if (logits_full == nullptr || logits_compressed == nullptr || n == 0) {
        r.reason = "NODATA:empty-input";
        return r;
    }
    for (uint32_t i = 0; i < n; ++i) {
        if (!std::isfinite(logits_full[i]) || !std::isfinite(logits_compressed[i])) {
            r.reason = "RED:non-finite-input";
            return r;
        }
    }
    double mf = logits_full[0], mc = logits_compressed[0];
    for (uint32_t i = 1; i < n; ++i) {
        mf = std::max<double>(mf, logits_full[i]);
        mc = std::max<double>(mc, logits_compressed[i]);
    }
    double zf = 0.0, zc = 0.0;
    for (uint32_t i = 0; i < n; ++i) {
        zf += std::exp(static_cast<double>(logits_full[i]) - mf);
        zc += std::exp(static_cast<double>(logits_compressed[i]) - mc);
    }
    const double logzf = mf + std::log(zf);
    const double logzc = mc + std::log(zc);
    double kl = 0.0;
    double max_delta = 0.0;
    double dot = 0.0, nf = 0.0, nc = 0.0;
    for (uint32_t i = 0; i < n; ++i) {
        const double p = std::exp(static_cast<double>(logits_full[i]) - logzf);
        const double lp = static_cast<double>(logits_full[i]) - logzf;
        const double lq = static_cast<double>(logits_compressed[i]) - logzc;
        kl += p * (lp - lq);
        max_delta = std::max(max_delta,
                             std::fabs(static_cast<double>(logits_full[i]) -
                                       static_cast<double>(logits_compressed[i])));
        dot += static_cast<double>(logits_full[i]) * logits_compressed[i];
        nf += static_cast<double>(logits_full[i]) * logits_full[i];
        nc += static_cast<double>(logits_compressed[i]) * logits_compressed[i];
    }
    if (kl < 0.0 && kl > -1e-12) kl = 0.0;
    r.kl = kl;
    r.max_abs_logit_delta = max_delta;
    r.kl_bound = 2.0 * max_delta;
    std::vector<uint32_t> order(n);
    for (uint32_t i = 0; i < n; ++i) order[i] = i;
    const auto by_value = [&](const float * v) {
        std::stable_sort(order.begin(), order.end(), [&](uint32_t x, uint32_t y) {
            if (v[x] != v[y]) return v[x] > v[y];
            return x < y;
        });
    };
    const uint32_t ks[3] = {1, 5, 10};
    for (int t = 0; t < 3; ++t) {
        const uint32_t k = std::min(ks[t], n);
        by_value(logits_full);
        std::vector<uint32_t> top_full(order.begin(), order.begin() + k);
        by_value(logits_compressed);
        std::vector<uint32_t> top_comp(order.begin(), order.begin() + k);
        uint32_t hit = 0;
        for (uint32_t a : top_full)
            for (uint32_t b : top_comp)
                if (a == b) { ++hit; break; }
        r.topk_overlap[t] = static_cast<double>(hit) / k;
    }
    r.cosine = (nf > 0.0 && nc > 0.0) ? dot / (std::sqrt(nf) * std::sqrt(nc)) : 0.0;
    r.ok = true;
    r.reason = "OK";
    return r;
}

namespace {

// ---- raw pointer writers (header patching) ---------------------------------

void store_u16(uint8_t * p, uint16_t v) {
    p[0] = static_cast<uint8_t>(v & 0xFFu);
    p[1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
}
void store_u32(uint8_t * p, uint32_t v) {
    for (int i = 0; i < 4; ++i) p[i] = static_cast<uint8_t>((v >> (8 * i)) & 0xFFu);
}
void store_u64(uint8_t * p, uint64_t v) {
    for (int i = 0; i < 8; ++i) p[i] = static_cast<uint8_t>((v >> (8 * i)) & 0xFFu);
}

// ---- frontier construction -------------------------------------------------

void build_frontier(const StrKvBlockView & b, const StrKvConfig & cfg,
                    double eps, BlockFrontier & front) {
    front = BlockFrontier{};
    front.eps = eps;
    front.key = StrKvDriftKey{b.layer, b.head, b.kind};
    front.salience = mean_salience(b.salience, b.tokens);

    const uint32_t tokens = b.tokens;
    const uint32_t dim = b.dim;
    const size_t elements = static_cast<size_t>(tokens) * dim;
    const uint32_t raw_bytes = static_cast<uint32_t>(elements * 4);
    front.raw_payload_bytes = raw_bytes;

    std::vector<float> a_in(b.data, b.data + elements);
    const double norm_orig = l2_norm(a_in);

    // Exact raw exception (F2). Always constructed; availability is policy.
    {
        Candidate c;
        c.kind = StrKvBlockKind::Raw;
        c.tx = StrKvTransform::Identity;
        c.base = StrKvBaseKind::None;
        c.dim = dim;
        c.d0 = tokens;
        c.d1 = dim;
        c.d2 = 1;
        c.payload.reserve(raw_bytes);
        for (float x : a_in) put_f32(c.payload, x);
        c.payload_bytes = raw_bytes;
        front.raw = std::move(c);
        front.raw_available = cfg.allow_raw_fallback || cfg.force_lossless;
    }
    if (cfg.force_lossless) return;
    if (norm_orig <= 0.0) return; // all-zero block: exact raw zeros

    std::vector<StrKvTransform> txs;
    if (cfg.allow_identity) txs.push_back(StrKvTransform::Identity);
    if (cfg.allow_hadamard) txs.push_back(StrKvTransform::Hadamard);
    if (cfg.allow_dct_tokens) txs.push_back(StrKvTransform::Dct2Tokens);
    if (cfg.allow_combined) txs.push_back(StrKvTransform::HadamardDct2);
    if (!cfg.pca_basis.empty()) txs.push_back(StrKvTransform::PcaBasis);

    for (StrKvTransform tx : txs) {
        if (front.evaluated >= cfg.max_candidates) break;
        if (!transform_applicable(tx, cfg, tokens, dim)) continue;
        std::vector<float> a_tx;
        if (!apply_transform(tx, cfg, a_in, tokens, dim, false, a_tx)) continue;
        if (!all_finite(a_tx)) continue;
        const double norm = l2_norm(a_tx);
        if (norm <= 0.0) continue;

        // ---- degenerate base: B = 0, e_tt = 0 (pure residual quantizer) ----
        if (cfg.allow_zero_base) {
            BaseResult zero;
            zero.ok = true;
            zero.kind = StrKvBaseKind::None;
            zero.d0 = tokens;
            zero.d1 = dim;
            zero.d2 = 1;
            zero.r0 = 0;
            zero.r1 = 0;
            zero.dense.assign(elements, 0.0f);
            zero.e_tt_rel = 0.0;
            evaluate_base(cfg, tx, zero, a_tx, norm, eps, front);
        }

        // ---- multi-mode TT base -------------------------------------------
        const bool base_search =
            elements <= kvtt::kKvTensorMaxElements &&
            jacobi_affordable(tokens, dim, cfg.jacobi_sweeps);
        if (base_search && cfg.allow_tt && !cfg.tt_rank_ladder.empty()) {
            uint32_t d0 = 0, d1 = 0, d2 = 0;
            if (cfg.tt_d0 || cfg.tt_d1 || cfg.tt_d2) {
                d0 = cfg.tt_d0;
                d1 = cfg.tt_d1;
                d2 = cfg.tt_d2;
            } else {
                auto_factor_shape(tokens, dim, d0, d1, d2);
            }
            uint64_t prod = 0;
            if (d0 > 0 && d1 > 0 && d2 > 0 && mul_ok(d0, d1, prod) && mul_ok(prod, d2, prod) &&
                prod == elements && d0 <= kStrKvMaxDim && d1 <= kStrKvMaxDim &&
                d2 <= kStrKvMaxDim) {
                std::vector<double> a0(static_cast<size_t>(d0) * d1 * d2);
                for (size_t i = 0; i < elements; ++i) a0[i] = a_tx[i];
                SvdResult sv0;
                if (jacobi_svd(a0, d0, d1 * d2, cfg.jacobi_sweeps, cfg.jacobi_tol, sv0)) {
                    const std::vector<RankPair> pairs = make_rank_pairs(cfg, d0, d1, d2);
                    for (const RankPair & rp : pairs) {
                        if (front.evaluated >= cfg.max_candidates) break;
                        BaseResult base;
                        if (!tt_base_from_svd(a0, d0, d1, d2, rp.r0, rp.r1, sv0,
                                              cfg.jacobi_sweeps, cfg.jacobi_tol,
                                              norm, base)) {
                            continue;
                        }
                        evaluate_base(cfg, tx, base, a_tx, norm, eps, front);
                    }
                }
            }
        }

        // ---- 2-D low-rank matched control ----------------------------------
        if (base_search && cfg.allow_matrix && !cfg.matrix_rank_ladder.empty()) {
            std::vector<double> am(elements);
            for (size_t i = 0; i < elements; ++i) am[i] = a_tx[i];
            SvdResult sv;
            if (jacobi_svd(am, tokens, dim, cfg.jacobi_sweeps, cfg.jacobi_tol, sv)) {
                std::vector<uint32_t> ranks = cfg.matrix_rank_ladder;
                std::sort(ranks.begin(), ranks.end());
                ranks.erase(std::unique(ranks.begin(), ranks.end()), ranks.end());
                for (uint32_t r : ranks) {
                    if (front.evaluated >= cfg.max_candidates) break;
                    BaseResult base;
                    if (!matrix_base_from_svd(sv, tokens, dim, r, norm, base)) continue;
                    evaluate_base(cfg, tx, base, a_tx, norm, eps, front);
                }
            }
        }
    }

    // All-in no-gain floor: never keep a rung that cannot beat raw/min_ratio.
    if (cfg.min_ratio > 1.0) {
        const double max_bytes = static_cast<double>(raw_bytes) / cfg.min_ratio;
        front.pareto.erase(
            std::remove_if(front.pareto.begin(), front.pareto.end(),
                           [&](const Candidate & c) {
                               return static_cast<double>(c.payload_bytes) > max_bytes;
                           }),
            front.pareto.end());
    }

    // Pareto prune: ascending bytes, strictly decreasing measured error.
    std::sort(front.pareto.begin(), front.pareto.end(), CandidateLess{});
    std::vector<Candidate> kept;
    double best = std::numeric_limits<double>::infinity();
    for (Candidate & c : front.pareto) {
        if (c.e_meas < best - 1e-15) {
            best = c.e_meas;
            kept.push_back(std::move(c));
        }
    }
    front.pareto = std::move(kept);
}

// -----------------------------------------------------------------------------
// Payload block decode (shared by decode and the encoder's final verification)
// -----------------------------------------------------------------------------

StrKvStatus decode_payload_block(const TableEntry & e, const uint8_t * payload,
                                 const StrKvConfig & cfg, StrKvDecodedBlock & out,
                                 StrKvStats * stats) {
    out = StrKvDecodedBlock{};
    if (payload == nullptr) return StrKvStatus::MalformedPayload;
    ByteReader rd;
    rd.p = payload;
    rd.len = e.payload_bytes;
    const uint8_t sub_version = rd.u8();
    const uint8_t base_kind_u = rd.u8();
    const uint8_t residual_u = rd.u8();
    const uint8_t sflags = rd.u8();
    const uint32_t dim = rd.u32();
    const uint32_t d0 = rd.u32();
    const uint32_t d1 = rd.u32();
    const uint32_t d2 = rd.u32();
    const float e_tt_f = rd.f32();
    const float residual_f = rd.f32();
    const float measured_f = rd.f32();
    const float cert_f = rd.f32();
    const uint32_t residual_len = rd.u32();
    const uint32_t sparse_count = rd.u32();
    if (!rd.ok) return StrKvStatus::MalformedPayload;
    if (sub_version != kStrKvSubVersion) return StrKvStatus::UnsupportedVersion;
    if (base_kind_u > 2) return StrKvStatus::MalformedPayload;
    if (residual_u > 3) return StrKvStatus::MalformedPayload;
    if ((sflags & ~kStrKvKnownSubFlags) != 0) return StrKvStatus::MalformedPayload;
    if (dim == 0 || dim > kStrKvMaxDim) return StrKvStatus::DecodeOverflow;
    if (e.t_len == 0 || e.t_len > kStrKvMaxTokens) return StrKvStatus::DecodeOverflow;
    uint64_t elements = 0;
    if (!mul_ok(e.t_len, dim, elements)) return StrKvStatus::DecodeOverflow;
    if (elements == 0 || elements > kStrKvMaxElements) return StrKvStatus::DecodeOverflow;
    if (!std::isfinite(e_tt_f) || e_tt_f < 0.0f ||
        !std::isfinite(residual_f) || residual_f < 0.0f ||
        !std::isfinite(measured_f) || measured_f < 0.0f ||
        !std::isfinite(cert_f) || cert_f < 0.0f) {
        return StrKvStatus::MalformedPayload;
    }
    if (!cert_holds(measured_f, cert_f, 1e-4)) return StrKvStatus::CertificateViolation;
    if ((sflags & kStrKvSubFlagSparse) != (sparse_count > 0 ? kStrKvSubFlagSparse : 0))
        return StrKvStatus::MalformedPayload;
    if ((sflags & kStrKvSubFlagResidual) != (residual_len > 0 ? kStrKvSubFlagResidual : 0))
        return StrKvStatus::MalformedPayload;
    if ((residual_u == 0) != (residual_len == 0)) return StrKvStatus::MalformedPayload;
    if (residual_len > 0 && e.bits == 0) return StrKvStatus::MalformedPayload;
    if (residual_len == 0 && e.bits != 0) return StrKvStatus::MalformedPayload;
    if (sparse_count > kStrKvMaxSparsePairs) return StrKvStatus::DecodeOverflow;

    const StrKvBaseKind base_kind = static_cast<StrKvBaseKind>(base_kind_u);
    const StrKvResidualCodec residual = static_cast<StrKvResidualCodec>(residual_u);
    uint64_t c0 = 0, c1 = 0, c2 = 0;
    uint32_t r0 = 0, r1 = 0;
    if (base_kind == StrKvBaseKind::None) {
        if (e.rank[0] != 0 || e.rank[1] != 0) return StrKvStatus::MalformedPayload;
        if (d2 != 1) return StrKvStatus::ShapeMismatch;
        if (d0 == 0 || d1 == 0 || d0 > kStrKvMaxDim || d1 > kStrKvMaxDim)
            return StrKvStatus::DecodeOverflow;
        uint64_t prod = 0;
        if (!mul_ok(d0, d1, prod)) return StrKvStatus::DecodeOverflow;
        if (prod != elements) return StrKvStatus::ShapeMismatch;
    } else if (base_kind == StrKvBaseKind::Tt3D) {
        if (d0 == 0 || d1 == 0 || d2 == 0 ||
            d0 > kStrKvMaxDim || d1 > kStrKvMaxDim || d2 > kStrKvMaxDim)
            return StrKvStatus::DecodeOverflow;
        uint64_t prod = 0;
        if (!mul_ok(d0, d1, prod) || !mul_ok(prod, d2, prod)) return StrKvStatus::DecodeOverflow;
        if (prod != elements) return StrKvStatus::ShapeMismatch;
        r0 = e.rank[0];
        r1 = e.rank[1];
        if (r0 < 1 || r0 > kStrKvMaxRank || r1 < 1 || r1 > kStrKvMaxRank)
            return StrKvStatus::MalformedPayload;
        if (r0 > d0 || r0 > static_cast<uint64_t>(d1) * d2) return StrKvStatus::MalformedPayload;
        if (r1 > static_cast<uint64_t>(r0) * d1 || r1 > d2) return StrKvStatus::MalformedPayload;
        uint64_t t = 0;
        if (!mul_ok(d0, r0, c0) || !mul_ok(r0, d1, t) || !mul_ok(t, r1, c1) ||
            !mul_ok(r1, d2, c2))
            return StrKvStatus::DecodeOverflow;
    } else {
        if (d2 != 1) return StrKvStatus::ShapeMismatch;
        if (d0 == 0 || d1 == 0 || d0 > kStrKvMaxDim || d1 > kStrKvMaxDim)
            return StrKvStatus::DecodeOverflow;
        uint64_t prod = 0;
        if (!mul_ok(d0, d1, prod)) return StrKvStatus::DecodeOverflow;
        if (prod != elements) return StrKvStatus::ShapeMismatch;
        r0 = e.rank[0];
        if (r0 < 1 || r0 > kStrKvMaxRank || r0 > std::min(d0, d1) || e.rank[1] != 0)
            return StrKvStatus::MalformedPayload;
        if (!mul_ok(d0, r0, c0) || !mul_ok(r0, d1, c1)) return StrKvStatus::DecodeOverflow;
    }

    uint64_t core_floats = 0;
    if (!mul_ok(c0, 1, core_floats)) return StrKvStatus::DecodeOverflow;
    for (uint64_t v : {c1, c2}) {
        if (core_floats > std::numeric_limits<uint64_t>::max() - v)
            return StrKvStatus::DecodeOverflow;
        core_floats += v;
    }
    if (core_floats > (1ull << 24)) return StrKvStatus::DecodeOverflow;
    uint64_t core_bytes = 0;
    if (!mul_ok(core_floats, 4, core_bytes)) return StrKvStatus::DecodeOverflow;
    uint64_t sparse_bytes = 0;
    if (!mul_ok(sparse_count, 8, sparse_bytes)) return StrKvStatus::DecodeOverflow;
    uint64_t expected_rest = core_bytes;
    if (expected_rest > std::numeric_limits<uint64_t>::max() - residual_len)
        return StrKvStatus::DecodeOverflow;
    expected_rest += residual_len;
    if (expected_rest > std::numeric_limits<uint64_t>::max() - sparse_bytes)
        return StrKvStatus::DecodeOverflow;
    expected_rest += sparse_bytes;
    if (expected_rest != rd.remaining()) return StrKvStatus::MalformedPayload;

    std::vector<float> core0(c0), core1(c1), core2(c2);
    for (float & x : core0) { x = rd.f32(); if (!std::isfinite(x)) return StrKvStatus::DecodeNonFinite; }
    for (float & x : core1) { x = rd.f32(); if (!std::isfinite(x)) return StrKvStatus::DecodeNonFinite; }
    for (float & x : core2) { x = rd.f32(); if (!std::isfinite(x)) return StrKvStatus::DecodeNonFinite; }
    if (!rd.ok) return StrKvStatus::MalformedPayload;

    std::vector<uint8_t> residual_wire(residual_len);
    for (uint8_t & x : residual_wire) x = rd.u8();
    if (!rd.ok) return StrKvStatus::MalformedPayload;

    std::vector<std::pair<uint32_t, float>> pairs;
    pairs.reserve(sparse_count);
    uint32_t prev = 0;
    bool first = true;
    for (uint32_t i = 0; i < sparse_count; ++i) {
        const uint32_t idx = rd.u32();
        const float val = rd.f32();
        if (!rd.ok) return StrKvStatus::MalformedPayload;
        if (!std::isfinite(val)) return StrKvStatus::DecodeNonFinite;
        if (idx >= elements) return StrKvStatus::MalformedPayload;
        if (!first && idx <= prev) return StrKvStatus::MalformedPayload;
        prev = idx;
        first = false;
        pairs.emplace_back(idx, val);
    }
    if (!rd.ok) return StrKvStatus::MalformedPayload;

    std::vector<float> base_dense;
    if (base_kind == StrKvBaseKind::None) {
        base_dense.assign(static_cast<size_t>(elements), 0.0f);
    } else if (!reconstruct_base(base_kind, d0, d1, d2, r0, r1,
                                 core0, core1, core2, base_dense)) {
        return StrKvStatus::MalformedPayload;
    }
    if (base_dense.size() != elements) return StrKvStatus::MalformedPayload;

    std::vector<float> recon = base_dense;
    if (residual_len > 0) {
        std::vector<float> residual_dense;
        if (!decode_residual(residual, residual_wire.data(), residual_wire.size(),
                             static_cast<size_t>(elements), residual_dense))
            return StrKvStatus::ResidualInvalid;
        for (size_t i = 0; i < recon.size(); ++i) recon[i] += residual_dense[i];
    }
    for (const auto & p : pairs) recon[p.first] += p.second;

    std::vector<float> decoded;
    if (!apply_transform(static_cast<StrKvTransform>(e.transform), cfg, recon,
                         e.t_len, dim, true, decoded))
        return StrKvStatus::MalformedPayload;
    if (decoded.size() != elements) return StrKvStatus::MalformedPayload;
    if (!all_finite(decoded)) return StrKvStatus::DecodeNonFinite;

    out.layer = e.layer;
    out.head = e.head;
    out.kind = static_cast<StrKvKind>(e.kind);
    out.transform = static_cast<StrKvTransform>(e.transform);
    out.block_kind = static_cast<StrKvBlockKind>(e.block_kind);
    out.base_kind = base_kind;
    out.residual_codec = residual;
    out.t0 = e.t0;
    out.tokens = e.t_len;
    out.dim = dim;
    out.rank0 = r0;
    out.rank1 = r1;
    out.bits = e.bits;
    out.sparse_pairs = sparse_count;
    out.lossless = false;
    out.error_measured = true;
    out.recorded_rel_error = measured_f;
    out.certified_rel_error = cert_f;
    out.data = std::move(decoded);

    if (stats) {
        stats->base_bytes += core_bytes;
        stats->residual_bytes += residual_len;
        stats->outlier_bytes += sparse_bytes;
        stats->sparse_pairs += sparse_count;
        if (base_kind == StrKvBaseKind::Tt3D) ++stats->tt_blocks;
        else if (base_kind == StrKvBaseKind::MatrixLowRank) ++stats->matrix_blocks;
        if (residual == StrKvResidualCodec::Kvql) ++stats->kvql_blocks;
        else if (residual == StrKvResidualCodec::Kvmp) ++stats->kvmp_blocks;
        else if (residual == StrKvResidualCodec::Kvre) ++stats->kvre_blocks;
        if (residual != StrKvResidualCodec::None) ++stats->residual_blocks;
        if (e.transform <= 4) ++stats->transform_counts[e.transform];
    }
    return StrKvStatus::Ok;
}

} // namespace

// -----------------------------------------------------------------------------
// Encode
// -----------------------------------------------------------------------------

StrKvStatus str_kv_encode_blocks(const std::vector<StrKvBlockView> & blocks,
                                 const StrKvConfig & cfg,
                                 std::vector<uint8_t> & wire,
                                 StrKvStats * stats) {
    wire.clear();
    if (stats) *stats = StrKvStats{};
    StrKvStats local;
    StrKvStats & st = stats ? *stats : local;
    // F4 typed refusal: counts a block/envelope that could not be represented
    // within the declared budget or gain floor (never a silent fallback).
    auto refuse = [&](StrKvStatus s) {
        st.fallback_refusal = 1;
        st.status = s;
        return s;
    };

    std::string reason;
    if (!str_kv_config_valid(cfg, &reason)) {
        st.status = StrKvStatus::InvalidConfig;
        return st.status;
    }
    if (blocks.empty()) {
        st.status = StrKvStatus::EmptyInput;
        return st.status;
    }
    if (blocks.size() > kStrKvMaxBlockCount) {
        st.status = StrKvStatus::LimitExceeded;
        return st.status;
    }

    uint64_t total_elements = 0;
    for (const StrKvBlockView & b : blocks) {
        if (b.data == nullptr) {
            st.status = StrKvStatus::InvalidArgument;
            return st.status;
        }
        if (b.tokens == 0 || b.dim == 0 || b.tokens > kStrKvMaxTokens ||
            b.dim > kStrKvMaxDim) {
            st.status = StrKvStatus::ShapeOverflow;
            return st.status;
        }
        uint64_t elements = 0;
        if (!mul_ok(b.tokens, b.dim, elements) || elements > kStrKvMaxElements) {
            st.status = StrKvStatus::ShapeOverflow;
            return st.status;
        }
        if (total_elements > kStrKvMaxElements - elements) {
            st.status = StrKvStatus::ShapeOverflow;
            return st.status;
        }
        total_elements += elements;
        for (uint64_t i = 0; i < elements; ++i) {
            if (!finite_float(b.data[i])) {
                st.status = StrKvStatus::NonFiniteInput;
                return st.status;
            }
        }
        if (b.salience != nullptr) {
            for (uint32_t t = 0; t < b.tokens; ++t) {
                if (!std::isfinite(b.salience[t]) || b.salience[t] < 0.0f) {
                    st.status = StrKvStatus::InvalidArgument;
                    return st.status;
                }
            }
        }
    }
    const uint64_t total_raw = total_elements * 4;

    // ---- per-block frontiers ------------------------------------------------
    std::vector<BlockFrontier> fronts(blocks.size());
    bool any_salience_input = false;
    for (size_t i = 0; i < blocks.size(); ++i) {
        if (blocks[i].salience != nullptr) any_salience_input = true;
        double eps = cfg.max_rel_error;
        if (cfg.anchor_policy == StrKvAnchorPolicy::ProtectFinal && blocks[i].final_anchor)
            eps /= std::max(1.0, cfg.anchor_eps_divisor);
        // Exception eps for anchor rows is the tightened value; Off/Uniform use base.
        if (cfg.anchor_policy == StrKvAnchorPolicy::Off) eps = cfg.max_rel_error;
        build_frontier(blocks[i], cfg, eps, fronts[i]);
        st.candidates_evaluated += fronts[i].evaluated;
        if (fronts[i].cert_violation) ++st.certificate_violations;
    }

    // ---- selection ----------------------------------------------------------
    std::vector<Candidate> chosen(blocks.size());
    StrKvAllocResult alloc;
    const bool budget_mode = cfg.total_byte_budget > 0;

    if (!budget_mode) {
        for (size_t i = 0; i < blocks.size(); ++i) {
            if (!fronts[i].pareto.empty()) {
                chosen[i] = fronts[i].pareto[0];
            } else if (fronts[i].raw_available) {
                chosen[i] = fronts[i].raw;
                ++st.fallback_no_candidate;
                ++st.fallback_raw;
            } else {
                return refuse(StrKvStatus::NoGain);
            }
        }
    } else {
        uint64_t raw_reserved = 0;
        std::vector<size_t> cell_block;
        std::vector<StrKvAllocCell> cells;
        for (size_t i = 0; i < blocks.size(); ++i) {
            if (fronts[i].pareto.empty()) {
                if (!fronts[i].raw_available) {
                    return refuse(StrKvStatus::NoGain);
                }
                raw_reserved += fronts[i].raw.payload_bytes;
                ++st.fallback_no_candidate;
                ++st.fallback_raw;
            } else {
                StrKvAllocCell cell;
                cell.layer = blocks[i].layer;
                cell.head = blocks[i].head;
                cell.kind = blocks[i].kind;
                cell.salience = fronts[i].salience;
                for (const Candidate & c : fronts[i].pareto)
                    cell.rungs.push_back(StrKvRung{c.payload_bytes, c.e_meas});
                cell_block.push_back(i);
                cells.push_back(std::move(cell));
            }
        }
        if (raw_reserved > cfg.total_byte_budget) {
            return refuse(StrKvStatus::ByteBudgetUnsatisfiable);
        }
        st.budget_bytes = cfg.total_byte_budget;
        st.byte_budget_used = true;
        if (!cells.empty()) {
            StrKvAllocConfig acfg;
            acfg.byte_budget = cfg.total_byte_budget - raw_reserved;
            acfg.kv_split_k = cfg.kv_split_k;
            acfg.salience_enabled = cfg.salience_enabled;
            acfg.clip_lo = cfg.salience_clip_lo;
            acfg.clip_hi = cfg.salience_clip_hi;
            if (acfg.byte_budget == 0) {
                return refuse(StrKvStatus::ByteBudgetUnsatisfiable);
            }
            alloc = str_kv_allocate(cells, acfg);
            st.allocator_monotone = alloc.monotone;
            st.allocator_upgrades = alloc.upgrades;
            st.allocator_lambda = alloc.lambda;
            if (!alloc.ok) {
                return refuse(StrKvStatus::ByteBudgetUnsatisfiable);
            }
            for (size_t j = 0; j < cell_block.size(); ++j)
                chosen[cell_block[j]] = fronts[cell_block[j]].pareto[alloc.chosen[j]];
        }
        for (size_t i = 0; i < blocks.size(); ++i)
            if (fronts[i].pareto.empty()) chosen[i] = fronts[i].raw;
    }

    // ---- bounded drift / upgrade / disable ladder ---------------------------
    if (cfg.drift_enabled) {
        StrKvDriftConfig dcfg;
        dcfg.enabled = true;
        dcfg.band = cfg.drift_band;
        dcfg.decay = cfg.drift_decay;
        dcfg.hysteresis = cfg.drift_hysteresis;
        StrKvDriftMonitor monitor(dcfg);
        for (size_t i = 0; i < blocks.size(); ++i) {
            if (chosen[i].kind == StrKvBlockKind::Raw) continue;
            const StrKvDriftKey key{blocks[i].layer, blocks[i].head, blocks[i].kind};
            if (monitor.disabled(key)) {
                if (!fronts[i].raw_available) {
                    return refuse(StrKvStatus::ErrorBudgetUnsatisfiable);
                }
                chosen[i] = fronts[i].raw;
                continue;
            }
            const StrKvDriftAction action = monitor.observe(key, chosen[i].e_meas);
            if (action == StrKvDriftAction::Upgrade) {
                bool found = false;
                for (const Candidate & c : fronts[i].pareto) {
                    if (c.e_meas < chosen[i].e_meas - 1e-15) {
                        chosen[i] = c;
                        found = true;
                        break;
                    }
                }
                if (!found) {
                    if (!fronts[i].raw_available) {
                        return refuse(StrKvStatus::ErrorBudgetUnsatisfiable);
                    }
                    chosen[i] = fronts[i].raw;
                }
            } else if (action == StrKvDriftAction::Disable) {
                if (!fronts[i].raw_available) {
                    return refuse(StrKvStatus::ErrorBudgetUnsatisfiable);
                }
                chosen[i] = fronts[i].raw;
            }
        }
        st.drift_alarms = monitor.alarms();
        st.drift_upgrades = monitor.upgrades();
        st.drift_disabled = monitor.disables();
    }

    // ---- payload budget (no silent exceed) ---------------------------------
    uint64_t payload_sum = 0;
    for (const Candidate & c : chosen) {
        if (payload_sum > std::numeric_limits<uint64_t>::max() - c.payload_bytes) {
            st.status = StrKvStatus::ShapeOverflow;
            return st.status;
        }
        payload_sum += c.payload_bytes;
    }
    if (budget_mode && payload_sum > cfg.total_byte_budget) {
        return refuse(StrKvStatus::ByteBudgetUnsatisfiable);
    }

    // ---- final decode-and-measure verification -----------------------------
    double err_sum = 0.0;
    uint32_t err_count = 0;
    for (size_t i = 0; i < blocks.size(); ++i) {
        if (chosen[i].kind == StrKvBlockKind::Raw) continue;
        TableEntry te;
        te.layer = blocks[i].layer;
        te.head = blocks[i].head;
        te.kind = static_cast<uint8_t>(blocks[i].kind);
        te.transform = static_cast<uint8_t>(chosen[i].tx);
        te.rank[0] = static_cast<uint8_t>(chosen[i].r0);
        te.rank[1] = static_cast<uint8_t>(chosen[i].r1);
        te.bits = chosen[i].bits;
        te.block_kind = static_cast<uint8_t>(chosen[i].kind);
        te.t0 = blocks[i].t0;
        te.t_len = blocks[i].tokens;
        te.payload_off = 0;
        te.payload_bytes = chosen[i].payload_bytes;
        StrKvDecodedBlock dec;
        const StrKvStatus s = decode_payload_block(
            te, chosen[i].payload.data(), cfg, dec, nullptr);
        if (s != StrKvStatus::Ok) {
            st.status = s;
            return s;
        }
        const size_t elements = static_cast<size_t>(blocks[i].tokens) * blocks[i].dim;
        const std::vector<float> orig(blocks[i].data, blocks[i].data + elements);
        const double norm = l2_norm(orig);
        const double e_orig = norm > 0.0 ? l2_diff_norm(dec.data, orig) / norm : 0.0;
        if (!cert_holds(e_orig, chosen[i].cert, cfg.certificate_slack)) {
            ++st.certificate_violations;
            if (fronts[i].raw_available) {
                chosen[i] = fronts[i].raw;
                continue;
            }
            st.status = StrKvStatus::CertificateViolation;
            return st.status;
        }
        err_sum += e_orig;
        ++err_count;
        st.cert_max = std::max(st.cert_max, chosen[i].cert);
        st.e_tt_max = std::max(st.e_tt_max, chosen[i].e_tt_rel);
        st.rel_error_max = std::max(st.rel_error_max, e_orig);
    }
    if (err_count > 0) st.rel_error_mean = err_sum / err_count;

    // ---- assemble envelope --------------------------------------------------
    const size_t table_bytes = blocks.size() * kStrKvBlockEntryBytes;
    std::vector<uint8_t> payload;
    std::vector<TableEntry> entries(blocks.size());
    for (size_t i = 0; i < blocks.size(); ++i) {
        TableEntry & e = entries[i];
        e.layer = blocks[i].layer;
        e.head = blocks[i].head;
        e.kind = static_cast<uint8_t>(blocks[i].kind);
        e.transform = static_cast<uint8_t>(chosen[i].tx);
        e.rank[0] = static_cast<uint8_t>(chosen[i].r0);
        e.rank[1] = static_cast<uint8_t>(chosen[i].r1);
        e.bits = chosen[i].bits;
        e.block_kind = static_cast<uint8_t>(chosen[i].kind);
        e.t0 = blocks[i].t0;
        e.t_len = blocks[i].tokens;
        e.payload_off = static_cast<uint32_t>(payload.size());
        e.payload_bytes = chosen[i].payload_bytes;
        payload.insert(payload.end(), chosen[i].payload.begin(), chosen[i].payload.end());
        e.fnv = str_kv_fnv1a64(payload.data() + e.payload_off, e.payload_bytes);
    }

    std::vector<uint8_t> raw_concat;
    raw_concat.reserve(static_cast<size_t>(total_raw));
    for (const StrKvBlockView & b : blocks) {
        const size_t elements = static_cast<size_t>(b.tokens) * b.dim;
        for (size_t i = 0; i < elements; ++i) put_f32(raw_concat, b.data[i]);
    }
    uint8_t raw_sha[32];
    str_kv_sha256(raw_concat.data(), raw_concat.size(), raw_sha);
    uint8_t basis_sha[32] = {};
    bool pca_used = false;
    for (const Candidate & c : chosen) if (c.tx == StrKvTransform::PcaBasis) pca_used = true;
    if (pca_used)
        str_kv_sha256(reinterpret_cast<const uint8_t *>(cfg.pca_basis.data()),
                      cfg.pca_basis.size() * sizeof(float), basis_sha);

    uint32_t flags = 0;
    uint32_t raw_blocks = 0, sparse_blocks = 0;
    for (size_t i = 0; i < blocks.size(); ++i) {
        if (chosen[i].kind == StrKvBlockKind::Raw) ++raw_blocks;
        if (chosen[i].kind == StrKvBlockKind::SparseOutlier) ++sparse_blocks;
    }
    const uint32_t lossy_blocks = static_cast<uint32_t>(blocks.size()) - raw_blocks;
    if (pca_used) flags |= kStrKvFlagPcaBasis;
    if (sparse_blocks > 0) flags |= kStrKvFlagSparseOutlier;
    if (raw_blocks > 0 && lossy_blocks > 0) flags |= kStrKvFlagLosslessMixed;
    const bool salience_used = cfg.salience_enabled && any_salience_input;
    if (salience_used) flags |= kStrKvFlagSalience;
    if (!salience_used) flags |= kStrKvFlagUniformControl;
    if (budget_mode && !st.allocator_monotone) flags |= kStrKvFlagAllocNonMonotone;
    if (st.drift_alarms > 0) flags |= kStrKvFlagDrift;
    if (budget_mode) flags |= kStrKvFlagByteBudget;

    const size_t total_len = kStrKvHeaderBytes + table_bytes + payload.size();
    std::vector<uint8_t> out(total_len, 0);
    std::memcpy(out.data(), kStrKvMagic, 4);
    store_u16(out.data() + kStrKvOffsetVersion, kStrKvVersion);
    store_u16(out.data() + kStrKvOffsetHeaderBytes, static_cast<uint16_t>(kStrKvHeaderBytes));
    store_u32(out.data() + kStrKvOffsetFlags, flags);
    store_u64(out.data() + kStrKvOffsetRawBytes, total_raw);
    store_u64(out.data() + kStrKvOffsetWireBytes, total_len);
    store_u32(out.data() + kStrKvOffsetBlockCount, static_cast<uint32_t>(blocks.size()));
    store_u32(out.data() + kStrKvOffsetConfigDigest, str_kv_config_digest(cfg));
    store_u32(out.data() + kStrKvOffsetReserved, 0);
    std::memcpy(out.data() + kStrKvOffsetRawSha, raw_sha, 32);
    std::memcpy(out.data() + kStrKvOffsetBasisSha, basis_sha, 32);
    for (size_t i = 0; i < entries.size(); ++i) {
        uint8_t * p = out.data() + kStrKvHeaderBytes + i * kStrKvBlockEntryBytes;
        const TableEntry & e = entries[i];
        store_u16(p, e.layer);
        store_u16(p + 2, e.head);
        p[4] = e.kind;
        p[5] = e.transform;
        for (int j = 0; j < 4; ++j) p[6 + j] = e.rank[j];
        p[10] = e.bits;
        p[11] = e.block_kind;
        store_u32(p + 12, e.t0);
        store_u32(p + 16, e.t_len);
        store_u32(p + 20, e.payload_off);
        store_u32(p + 24, e.payload_bytes);
        store_u64(p + 28, e.fnv);
    }
    std::memcpy(out.data() + kStrKvHeaderBytes + table_bytes, payload.data(), payload.size());
    uint8_t wire_sha[32];
    str_kv_sha256(out.data(), out.size(), wire_sha);
    std::memcpy(out.data() + kStrKvOffsetWireSha, wire_sha, 32);

    // All-in wire cap: max_wire_bytes == 0 means the documented hard limit.
    const uint64_t wire_cap =
        cfg.max_wire_bytes != 0 ? cfg.max_wire_bytes : kStrKvMaxWireBytes;
    if (out.size() > wire_cap) {
        st.fallback_refusal = 1;
        st.status = StrKvStatus::LimitExceeded;
        return st.status;
    }

    wire = std::move(out);

    // ---- stats --------------------------------------------------------------
    st.blocks = static_cast<uint32_t>(blocks.size());
    for (size_t i = 0; i < blocks.size(); ++i) {
        const Candidate & c = chosen[i];
        if (c.kind == StrKvBlockKind::Raw) {
            ++st.raw_blocks;
            st.raw_payload_bytes += c.payload_bytes;
        } else if (c.kind == StrKvBlockKind::SparseOutlier) {
            ++st.sparse_blocks;
            ++st.fallback_sparse;
            st.base_bytes += (c.core0.size() + c.core1.size() + c.core2.size()) * 4;
            st.outlier_bytes += c.sparse.size() * 8;
            st.sparse_pairs += c.sparse.size();
            if (c.base == StrKvBaseKind::Tt3D) ++st.tt_blocks;
            else if (c.base == StrKvBaseKind::MatrixLowRank) ++st.matrix_blocks;
            if (c.tx <= StrKvTransform::PcaBasis) ++st.transform_counts[static_cast<uint8_t>(c.tx)];
        } else {
            ++st.compressed_blocks;
            st.base_bytes += (c.core0.size() + c.core1.size() + c.core2.size()) * 4;
            st.residual_bytes += c.residual_wire.size();
            if (c.base == StrKvBaseKind::Tt3D) ++st.tt_blocks;
            else if (c.base == StrKvBaseKind::MatrixLowRank) ++st.matrix_blocks;
            if (c.residual == StrKvResidualCodec::Kvql) ++st.kvql_blocks;
            else if (c.residual == StrKvResidualCodec::Kvmp) ++st.kvmp_blocks;
            else if (c.residual == StrKvResidualCodec::Kvre) ++st.kvre_blocks;
            if (c.residual != StrKvResidualCodec::None) ++st.residual_blocks;
            if (c.tx <= StrKvTransform::PcaBasis) ++st.transform_counts[static_cast<uint8_t>(c.tx)];
        }
        if (c.bits > st.bits_max) st.bits_max = c.bits;
        const uint32_t rr = std::max(c.r0, c.r1);
        if (rr > st.rank_max) st.rank_max = static_cast<uint8_t>(std::min<uint32_t>(rr, 255));
    }
    st.lossless_mixed = raw_blocks > 0 && lossy_blocks > 0;
    st.salience_used = salience_used;
    st.uniform_control = !salience_used;
    st.elements = total_elements;
    st.raw_bytes = total_raw;
    st.header_bytes = kStrKvHeaderBytes;
    st.table_bytes = table_bytes;
    st.payload_bytes = payload.size();
    st.wire_bytes = wire.size();
    st.ratio = wire.empty() ? 1.0 : static_cast<double>(total_raw) / static_cast<double>(wire.size());
    st.bits_per_element_all_in =
        total_elements == 0 ? 0.0
                            : static_cast<double>(wire.size()) * 8.0 /
                                  static_cast<double>(total_elements);
    st.wire_sha256 = str_kv_sha256_hex(wire.data(), wire.size());
    st.raw_sha256 = kvtt::kv_tensor_digest_hex(raw_sha);
    st.status = StrKvStatus::Ok;
    return st.status;
}

// -----------------------------------------------------------------------------
// Inspect / decode
// -----------------------------------------------------------------------------

StrKvStatus str_kv_inspect(const uint8_t * wire, size_t wire_len, StrKvStats * stats) {
    if (stats) *stats = StrKvStats{};
    ParsedHeader h;
    std::vector<TableEntry> table;
    const uint8_t * payload = nullptr;
    size_t payload_len = 0;
    const StrKvStatus s = parse_envelope(wire, wire_len, h, table, payload, payload_len);
    if (s != StrKvStatus::Ok) {
        if (stats) stats->status = s;
        return s;
    }
    if (stats) {
        StrKvStats & st = *stats;
        st.blocks = h.block_count;
        st.raw_bytes = h.raw_bytes;
        st.elements = h.raw_bytes / 4;
        st.wire_bytes = wire_len;
        st.header_bytes = kStrKvHeaderBytes;
        st.table_bytes = static_cast<uint64_t>(h.block_count) * kStrKvBlockEntryBytes;
        st.payload_bytes = payload_len;
        st.ratio = wire_len == 0 ? 1.0
                                : static_cast<double>(h.raw_bytes) / static_cast<double>(wire_len);
        st.bits_per_element_all_in =
            h.raw_bytes == 0 ? 0.0
                             : static_cast<double>(wire_len) * 8.0 /
                                   static_cast<double>(h.raw_bytes / 4);
        st.lossless_mixed = (h.flags & kStrKvFlagLosslessMixed) != 0;
        st.salience_used = (h.flags & kStrKvFlagSalience) != 0;
        st.uniform_control = (h.flags & kStrKvFlagUniformControl) != 0;
        st.byte_budget_used = (h.flags & kStrKvFlagByteBudget) != 0;
        st.wire_sha256 = str_kv_sha256_hex(wire, wire_len);
        st.raw_sha256 = kvtt::kv_tensor_digest_hex(h.raw_sha);
        st.status = StrKvStatus::Ok;
    }
    return StrKvStatus::Ok;
}

StrKvStatus str_kv_decode_blocks(const uint8_t * wire, size_t wire_len,
                                 const StrKvConfig & cfg,
                                 std::vector<StrKvDecodedBlock> & out,
                                 StrKvStats * stats) {
    out.clear();
    if (stats) *stats = StrKvStats{};
    StrKvStats local;
    StrKvStats & st = stats ? *stats : local;

    ParsedHeader h;
    std::vector<TableEntry> table;
    const uint8_t * payload = nullptr;
    size_t payload_len = 0;
    StrKvStatus s = parse_envelope(wire, wire_len, h, table, payload, payload_len);
    if (s != StrKvStatus::Ok) {
        st.status = s;
        return s;
    }

    bool need_basis = false;
    for (const TableEntry & e : table)
        if (e.transform == static_cast<uint8_t>(StrKvTransform::PcaBasis)) need_basis = true;
    if (need_basis) {
        if (cfg.pca_basis.empty()) {
            st.status = StrKvStatus::BasisAbsent;
            return st.status;
        }
        uint8_t bsha[32];
        str_kv_sha256(reinterpret_cast<const uint8_t *>(cfg.pca_basis.data()),
                      cfg.pca_basis.size() * sizeof(float), bsha);
        if (std::memcmp(bsha, h.basis_sha, 32) != 0) {
            st.status = StrKvStatus::BasisMismatch;
            return st.status;
        }
    }

    uint64_t raw_total = 0;
    uint64_t elements_total = 0;
    bool any_sparse = false;
    bool any_raw = false;
    bool any_lossy = false;
    bool any_pca = false;
    double err_sum = 0.0;
    uint32_t err_count = 0;

    for (const TableEntry & e : table) {
        StrKvDecodedBlock d;
        d.layer = e.layer;
        d.head = e.head;
        d.kind = static_cast<StrKvKind>(e.kind);
        d.t0 = e.t0;
        d.tokens = e.t_len;
        if (e.block_kind == static_cast<uint8_t>(StrKvBlockKind::Raw)) {
            // Canonical raw entry: no transform, no ranks, no residual bits.
            if (e.transform != 0 || e.rank[0] != 0 || e.rank[1] != 0 || e.bits != 0) {
                st.status = StrKvStatus::NonCanonical;
                return st.status;
            }
            const uint64_t denom = 4ull * e.t_len;
            if (denom == 0 || e.payload_bytes % denom != 0) {
                st.status = StrKvStatus::MalformedPayload;
                return st.status;
            }
            const uint64_t dim = e.payload_bytes / denom;
            if (dim == 0 || dim > kStrKvMaxDim) {
                st.status = StrKvStatus::DecodeOverflow;
                return st.status;
            }
            const uint64_t elements = static_cast<uint64_t>(e.t_len) * dim;
            if (elements > kStrKvMaxElements) {
                st.status = StrKvStatus::DecodeOverflow;
                return st.status;
            }
            d.dim = static_cast<uint32_t>(dim);
            d.block_kind = StrKvBlockKind::Raw;
            d.lossless = true;
            d.data.resize(static_cast<size_t>(elements));
            const uint8_t * p = payload + e.payload_off;
            for (size_t i = 0; i < d.data.size(); ++i) {
                d.data[i] = read_f32(p + 4 * i);
                if (!std::isfinite(d.data[i])) {
                    st.status = StrKvStatus::DecodeNonFinite;
                    return st.status;
                }
            }
            any_raw = true;
            st.raw_payload_bytes += e.payload_bytes;
            ++st.raw_blocks;
        } else {
            s = decode_payload_block(e, payload + e.payload_off, cfg, d, &st);
            if (s != StrKvStatus::Ok) {
                st.status = s;
                return s;
            }
            any_lossy = true;
            if (e.block_kind == static_cast<uint8_t>(StrKvBlockKind::SparseOutlier)) {
                any_sparse = true;
                ++st.sparse_blocks;
            } else {
                ++st.compressed_blocks;
            }
            if (e.transform == static_cast<uint8_t>(StrKvTransform::PcaBasis))
                any_pca = true;
            err_sum += d.recorded_rel_error;
            ++err_count;
            st.rel_error_max = std::max(st.rel_error_max, d.recorded_rel_error);
            st.cert_max = std::max(st.cert_max, d.certified_rel_error);
            if (d.rank0 > st.rank_max) st.rank_max = static_cast<uint8_t>(std::min<uint32_t>(d.rank0, 255));
            if (d.bits > st.bits_max) st.bits_max = d.bits;
        }
        uint64_t block_raw = 0;
        if (!mul_ok(static_cast<uint64_t>(e.t_len), d.dim, block_raw)) {
            st.status = StrKvStatus::DecodeOverflow;
            return st.status;
        }
        if (block_raw > kStrKvMaxElements ||
            elements_total > kStrKvMaxElements - block_raw) {
            st.status = StrKvStatus::DecodeOverflow;
            return st.status;
        }
        elements_total += block_raw;
        if (block_raw > std::numeric_limits<uint64_t>::max() / 4) {
            st.status = StrKvStatus::DecodeOverflow;
            return st.status;
        }
        raw_total += block_raw * 4;
        out.push_back(std::move(d));
    }

    if (raw_total != h.raw_bytes) {
        st.status = StrKvStatus::MalformedHeader;
        return st.status;
    }
    if (((h.flags & kStrKvFlagSparseOutlier) != 0) != any_sparse) {
        st.status = StrKvStatus::MalformedHeader;
        return st.status;
    }
    if (((h.flags & kStrKvFlagLosslessMixed) != 0) != (any_raw && any_lossy)) {
        st.status = StrKvStatus::MalformedHeader;
        return st.status;
    }
    if (((h.flags & kStrKvFlagPcaBasis) != 0) != any_pca) {
        st.status = StrKvStatus::MalformedHeader;
        return st.status;
    }

    st.blocks = h.block_count;
    st.elements = elements_total;
    st.raw_bytes = h.raw_bytes;
    st.header_bytes = kStrKvHeaderBytes;
    st.table_bytes = static_cast<uint64_t>(h.block_count) * kStrKvBlockEntryBytes;
    st.payload_bytes = payload_len;
    st.wire_bytes = wire_len;
    st.ratio = wire_len == 0 ? 1.0
                            : static_cast<double>(h.raw_bytes) / static_cast<double>(wire_len);
    st.bits_per_element_all_in =
        elements_total == 0 ? 0.0
                            : static_cast<double>(wire_len) * 8.0 /
                                  static_cast<double>(elements_total);
    if (err_count > 0) st.rel_error_mean = err_sum / err_count;
    st.lossless_mixed = any_raw && any_lossy;
    st.salience_used = (h.flags & kStrKvFlagSalience) != 0;
    st.uniform_control = (h.flags & kStrKvFlagUniformControl) != 0;
    st.byte_budget_used = (h.flags & kStrKvFlagByteBudget) != 0;
    st.allocator_monotone = (h.flags & kStrKvFlagAllocNonMonotone) == 0;
    st.wire_sha256 = str_kv_sha256_hex(wire, wire_len);
    st.raw_sha256 = kvtt::kv_tensor_digest_hex(h.raw_sha);
    st.status = StrKvStatus::Ok;
    return StrKvStatus::Ok;
}

bool str_kv_verify_raw_provenance(const uint8_t * wire, size_t wire_len,
                                  const float * raw_concat, size_t raw_count) {
    if (wire == nullptr || (raw_concat == nullptr && raw_count != 0)) return false;
    ParsedHeader h;
    std::vector<TableEntry> table;
    const uint8_t * payload = nullptr;
    size_t payload_len = 0;
    if (parse_envelope(wire, wire_len, h, table, payload, payload_len) != StrKvStatus::Ok)
        return false;
    if (raw_count > std::numeric_limits<size_t>::max() / 4) return false;
    if (static_cast<uint64_t>(raw_count) * 4 != h.raw_bytes) return false;
    uint8_t digest[32];
    str_kv_sha256(reinterpret_cast<const uint8_t *>(raw_concat), raw_count * 4, digest);
    return std::memcmp(digest, h.raw_sha, 32) == 0;
}

// -----------------------------------------------------------------------------
// Receipt
// -----------------------------------------------------------------------------

std::string str_kv_receipt_canonical(const StrKvReceipt & r) {
    char buf[1024];
    std::snprintf(buf, sizeof(buf),
                  "STRKR1 version=%u blocks=%u compressed=%u sparse=%u raw=%u "
                  "raw_bytes=%llu wire_bytes=%llu payload=%llu ratio=%.9f "
                  "rel_max=%.9e rel_mean=%.9e cert_max=%.9e lossless_mixed=%d "
                  "cert_violations=%u wire_sha256=%s",
                  static_cast<unsigned>(r.version), r.blocks, r.compressed_blocks,
                  r.sparse_blocks, r.raw_blocks,
                  static_cast<unsigned long long>(r.raw_bytes),
                  static_cast<unsigned long long>(r.wire_bytes),
                  static_cast<unsigned long long>(r.payload_bytes),
                  r.ratio, r.rel_error_max, r.rel_error_mean, r.cert_max,
                  r.lossless_mixed ? 1 : 0, r.certificate_violations,
                  r.wire_sha256.c_str());
    return std::string(buf);
}

StrKvReceipt str_kv_receipt(const std::vector<uint8_t> & wire, const StrKvStats & stats) {
    StrKvReceipt r;
    r.version = kStrKvVersion;
    r.blocks = stats.blocks;
    r.compressed_blocks = stats.compressed_blocks;
    r.sparse_blocks = stats.sparse_blocks;
    r.raw_blocks = stats.raw_blocks;
    r.raw_bytes = stats.raw_bytes;
    r.wire_bytes = stats.wire_bytes != 0 ? stats.wire_bytes : wire.size();
    r.payload_bytes = stats.payload_bytes;
    r.ratio = stats.ratio;
    r.rel_error_max = stats.rel_error_max;
    r.rel_error_mean = stats.rel_error_mean;
    r.cert_max = stats.cert_max;
    r.lossless_mixed = stats.lossless_mixed;
    r.certificate_violations = stats.certificate_violations;
    r.wire_sha256 = str_kv_sha256_hex(wire.data(), wire.size());
    r.canonical = str_kv_receipt_canonical(r);
    r.receipt_sha256 = str_kv_sha256_hex(r.canonical.data(), r.canonical.size());
    return r;
}

} // namespace strkv
} // namespace cyber_llama
