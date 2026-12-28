// Deterministic cross-model KV transfer / adaptation bridge (clean-room CPU).
//
// C++17 standard library only: cyclic Jacobi symmetric eigensolver, thin SVD
// from the smaller Gram matrix, ridge/linear spectral solves, low-rank
// Procrustes truncation, diagonal-Mahalanobis OOD, SHA-256 and canonical
// JSON/wire serialization. No randomness is used in fitting, so identical
// inputs produce bit-identical parameters and SHAs.
//
// No quantum algorithm, no quantum speedup claim, no physical-spacetime claim.

#include "cyber_llama/kv_bridge.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string>
#include <utility>
#include <vector>

namespace cyber_llama {
namespace kvb {

namespace {

constexpr double kTiny = 1e-300;
constexpr double kVarFloor = 1e-12;

bool all_finite_f32(const std::vector<float> & v) {
    for (float x : v) {
        if (!std::isfinite(x)) {
            return false;
        }
    }
    return true;
}

bool all_finite_f64(const std::vector<double> & v) {
    for (double x : v) {
        if (!std::isfinite(x)) {
            return false;
        }
    }
    return true;
}

void normalize_zero(std::vector<double> & v) {
    for (double & x : v) {
        if (x == 0.0) {
            x = 0.0;
        }
    }
}

double clamp_unit(double x) {
    if (!std::isfinite(x) || x < 0.0) {
        return 0.0;
    }
    if (x > 1.0) {
        return 1.0;
    }
    return x;
}

bool method_valid(KvAdapterMethod m) {
    return m == KvAdapterMethod::Ridge ||
           m == KvAdapterMethod::LowRankProcrustes ||
           m == KvAdapterMethod::Linear;
}

bool validate_geometry(const KvGeometry & g) {
    if (g.n_layers == 0u || g.n_layers > kKvBridgeMaxLayers) {
        return false;
    }
    if (g.n_heads == 0u || g.head_dim == 0u) {
        return false;
    }
    const uint64_t width = static_cast<uint64_t>(g.n_heads) *
                           static_cast<uint64_t>(g.head_dim);
    if (width == 0u || width > kKvBridgeMaxWidth) {
        return false;
    }
    if (!std::isfinite(g.rotary_base) || g.rotary_base <= 0.0) {
        return false;
    }
    if (g.rotary_dim > g.head_dim) {
        return false;
    }
    if (g.gqa_group == 0u || g.gqa_group > g.n_heads) {
        return false;
    }
    return true;
}

bool validate_spec(const KvBridgeSpec & s) {
    if (!validate_geometry(s.src) || !validate_geometry(s.tgt)) {
        return false;
    }
    return s.src.n_layers == s.tgt.n_layers;
}

bool validate_config(const KvAdapterConfig & c) {
    if (!method_valid(c.method)) {
        return false;
    }
    if (!std::isfinite(c.ridge_lambda) || c.ridge_lambda < 0.0) {
        return false;
    }
    if (c.method == KvAdapterMethod::Ridge && !(c.ridge_lambda > 0.0)) {
        return false;
    }
    if (c.max_rank == 0u || c.max_rank > kKvBridgeMaxWidth) {
        return false;
    }
    if (c.min_pairs < 2u || c.min_pairs > kKvBridgeMaxPairs) {
        return false;
    }
    if (!std::isfinite(c.rank_tolerance) || c.rank_tolerance <= 0.0) {
        return false;
    }
    if (!std::isfinite(c.min_retained_energy) ||
        c.min_retained_energy < 0.0 || c.min_retained_energy > 1.0) {
        return false;
    }
    if (!std::isfinite(c.ood_sigma) || c.ood_sigma <= 0.0) {
        return false;
    }
    if (!std::isfinite(c.min_scale_ratio) || c.min_scale_ratio <= 0.0) {
        return false;
    }
    if (!std::isfinite(c.max_scale_ratio) ||
        c.max_scale_ratio < c.min_scale_ratio) {
        return false;
    }
    if (c.max_jacobi_sweeps == 0u || c.max_jacobi_sweeps > 500u) {
        return false;
    }
    return true;
}

// -----------------------------------------------------------------------------
// SHA-256 (FIPS 180-4)
// -----------------------------------------------------------------------------

uint32_t rotr32(uint32_t x, uint32_t n) {
    return (x >> n) | (x << (32u - n));
}

void sha256_compress(uint32_t h[8], const uint8_t block[64]) {
    static const uint32_t k[64] = {
        0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu,
        0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u, 0xd807aa98u, 0x12835b01u,
        0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u,
        0xc19bf174u, 0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu,
        0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau, 0x983e5152u,
        0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u,
        0x06ca6351u, 0x14292967u, 0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu,
        0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
        0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u,
        0xd6990624u, 0xf40e3585u, 0x106aa070u, 0x19a4c116u, 0x1e376c08u,
        0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu,
        0x682e6ff3u, 0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u,
        0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u,
    };

    uint32_t w[64];
    for (uint32_t i = 0; i < 16u; ++i) {
        w[i] = (static_cast<uint32_t>(block[i * 4u + 0u]) << 24) |
               (static_cast<uint32_t>(block[i * 4u + 1u]) << 16) |
               (static_cast<uint32_t>(block[i * 4u + 2u]) << 8) |
               (static_cast<uint32_t>(block[i * 4u + 3u]));
    }
    for (uint32_t i = 16u; i < 64u; ++i) {
        const uint32_t s0 = rotr32(w[i - 15u], 7u) ^
                            rotr32(w[i - 15u], 18u) ^ (w[i - 15u] >> 3u);
        const uint32_t s1 = rotr32(w[i - 2u], 17u) ^
                            rotr32(w[i - 2u], 19u) ^ (w[i - 2u] >> 10u);
        w[i] = w[i - 16u] + s0 + w[i - 7u] + s1;
    }

    uint32_t a = h[0], b = h[1], c = h[2], d = h[3];
    uint32_t e = h[4], f = h[5], g = h[6], hh = h[7];
    for (uint32_t i = 0; i < 64u; ++i) {
        const uint32_t s1 = rotr32(e, 6u) ^ rotr32(e, 11u) ^ rotr32(e, 25u);
        const uint32_t ch = (e & f) ^ ((~e) & g);
        const uint32_t t1 = hh + s1 + ch + k[i] + w[i];
        const uint32_t s0 = rotr32(a, 2u) ^ rotr32(a, 13u) ^ rotr32(a, 22u);
        const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        const uint32_t t2 = s0 + maj;
        hh = g;
        g = f;
        f = e;
        e = d + t1;
        d = c;
        c = b;
        b = a;
        a = t1 + t2;
    }

    h[0] += a;
    h[1] += b;
    h[2] += c;
    h[3] += d;
    h[4] += e;
    h[5] += f;
    h[6] += g;
    h[7] += hh;
}

struct Sha256Ctx {
    uint32_t h[8];
    uint8_t buf[64];
    size_t buf_len;
    uint64_t total;

    Sha256Ctx() : buf_len(0), total(0) {
        h[0] = 0x6a09e667u;
        h[1] = 0xbb67ae85u;
        h[2] = 0x3c6ef372u;
        h[3] = 0xa54ff53au;
        h[4] = 0x510e527fu;
        h[5] = 0x9b05688cu;
        h[6] = 0x1f83d9abu;
        h[7] = 0x5be0cd19u;
    }

    void update(const uint8_t * data, size_t len) {
        if (len == 0u) {
            return;
        }
        total += len;
        size_t off = 0u;
        if (buf_len > 0u) {
            const size_t take = std::min<size_t>(64u - buf_len, len);
            std::memcpy(buf + buf_len, data, take);
            buf_len += take;
            off += take;
            if (buf_len == 64u) {
                sha256_compress(h, buf);
                buf_len = 0u;
            }
        }
        while (off + 64u <= len) {
            sha256_compress(h, data + off);
            off += 64u;
        }
        if (off < len) {
            buf_len = len - off;
            std::memcpy(buf, data + off, buf_len);
        }
    }

    void update_u32(uint32_t v) {
        uint8_t b[4] = {
            static_cast<uint8_t>(v & 0xffu),
            static_cast<uint8_t>((v >> 8u) & 0xffu),
            static_cast<uint8_t>((v >> 16u) & 0xffu),
            static_cast<uint8_t>((v >> 24u) & 0xffu),
        };
        update(b, 4u);
    }

    void update_f32(float v) {
        uint32_t bits = 0;
        std::memcpy(&bits, &v, sizeof(bits));
        update_u32(bits);
    }

    void final(uint8_t out[32]) {
        const uint64_t bit_len = total * 8u;
        uint8_t pad[128];
        std::memset(pad, 0, sizeof(pad));
        const size_t rem = static_cast<size_t>(total % 64u);
        std::memcpy(pad, buf, rem);
        pad[rem] = 0x80u;
        const size_t pad_len = (rem < 56u) ? 64u : 128u;
        for (uint32_t i = 0; i < 8u; ++i) {
            pad[pad_len - 1u - i] =
                    static_cast<uint8_t>((bit_len >> (8u * i)) & 0xffu);
        }
        sha256_compress(h, pad);
        if (pad_len == 128u) {
            sha256_compress(h, pad + 64u);
        }
        for (uint32_t i = 0; i < 8u; ++i) {
            out[i * 4u + 0u] = static_cast<uint8_t>((h[i] >> 24u) & 0xffu);
            out[i * 4u + 1u] = static_cast<uint8_t>((h[i] >> 16u) & 0xffu);
            out[i * 4u + 2u] = static_cast<uint8_t>((h[i] >> 8u) & 0xffu);
            out[i * 4u + 3u] = static_cast<uint8_t>(h[i] & 0xffu);
        }
    }
};

std::string hex_from_digest(const uint8_t digest[32]) {
    static const char * kHex = "0123456789abcdef";
    std::string out(64u, '0');
    for (size_t i = 0; i < 32u; ++i) {
        out[i * 2u] = kHex[(digest[i] >> 4u) & 0x0fu];
        out[i * 2u + 1u] = kHex[digest[i] & 0x0fu];
    }
    return out;
}

std::string sha256_ctx_hex(Sha256Ctx & ctx) {
    uint8_t digest[32];
    ctx.final(digest);
    return hex_from_digest(digest);
}

std::string sha256_bytes_hex(const void * data, size_t len) {
    Sha256Ctx ctx;
    if (data != nullptr && len > 0u) {
        ctx.update(static_cast<const uint8_t *>(data), len);
    }
    return sha256_ctx_hex(ctx);
}

bool is_hex64(const std::string & s) {
    if (s.size() != 64u) {
        return false;
    }
    for (char c : s) {
        const bool ok = (c >= '0' && c <= '9') ||
                        (c >= 'a' && c <= 'f');
        if (!ok) {
            return false;
        }
    }
    return true;
}

// -----------------------------------------------------------------------------
// Canonical JSON helpers
// -----------------------------------------------------------------------------

void append_json_string(std::string & s, const std::string & v) {
    s.push_back('"');
    for (char c : v) {
        const unsigned char u = static_cast<unsigned char>(c);
        if (c == '"' || c == '\\') {
            s.push_back('\\');
            s.push_back(c);
        } else if (u >= 0x20u && u < 0x7fu) {
            s.push_back(c);
        } else {
            static const char * kHex = "0123456789abcdef";
            s += "\\u00";
            s.push_back(kHex[(u >> 4u) & 0x0fu]);
            s.push_back(kHex[u & 0x0fu]);
        }
    }
    s.push_back('"');
}

std::string fmt_double(double x) {
    if (x == 0.0) {
        x = 0.0;
    }
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%.17g", x);
    return std::string(buf);
}

void append_double(std::string & s, double x) {
    s += fmt_double(x);
}

void append_bool(std::string & s, bool b) {
    s += (b ? "true" : "false");
}

void append_vec_d(std::string & s, const std::vector<double> & v) {
    s.push_back('[');
    for (size_t i = 0; i < v.size(); ++i) {
        if (i > 0u) {
            s.push_back(',');
        }
        append_double(s, v[i]);
    }
    s.push_back(']');
}

void append_geometry_json(std::string & s, const KvGeometry & g) {
    s += "{\"n_layers\":";
    s += std::to_string(g.n_layers);
    s += ",\"n_heads\":";
    s += std::to_string(g.n_heads);
    s += ",\"head_dim\":";
    s += std::to_string(g.head_dim);
    s += ",\"rotary_base\":";
    append_double(s, g.rotary_base);
    s += ",\"rotary_dim\":";
    s += std::to_string(g.rotary_dim);
    s += ",\"gqa_group\":";
    s += std::to_string(g.gqa_group);
    s.push_back('}');
}

void append_config_json(std::string & s, const KvAdapterConfig & c) {
    s += "{\"method\":";
    s += std::to_string(static_cast<uint32_t>(c.method));
    s += ",\"ridge_lambda\":";
    append_double(s, c.ridge_lambda);
    s += ",\"max_rank\":";
    s += std::to_string(c.max_rank);
    s += ",\"min_pairs\":";
    s += std::to_string(c.min_pairs);
    s += ",\"rank_tolerance\":";
    append_double(s, c.rank_tolerance);
    s += ",\"min_retained_energy\":";
    append_double(s, c.min_retained_energy);
    s += ",\"ood_sigma\":";
    append_double(s, c.ood_sigma);
    s += ",\"min_scale_ratio\":";
    append_double(s, c.min_scale_ratio);
    s += ",\"max_scale_ratio\":";
    append_double(s, c.max_scale_ratio);
    s += ",\"max_jacobi_sweeps\":";
    s += std::to_string(c.max_jacobi_sweeps);
    s += ",\"rotary_align\":";
    append_bool(s, c.rotary_align);
    s.push_back('}');
}

std::string channel_params_canonical_json(const KvChannelAdapter & c) {
    std::string s = "{\"fit_status\":";
    s += std::to_string(static_cast<int32_t>(c.fit_status));
    s += ",\"calibrated\":";
    append_bool(s, c.calibrated);
    s += ",\"src_width\":";
    s += std::to_string(c.src_width);
    s += ",\"tgt_width\":";
    s += std::to_string(c.tgt_width);
    s += ",\"rank\":";
    s += std::to_string(c.rank);
    s += ",\"pairs\":";
    s += std::to_string(c.pairs);
    s += ",\"ridge_lambda\":";
    append_double(s, c.ridge_lambda);
    s += ",\"residual_rel_rms\":";
    append_double(s, c.residual_rel_rms);
    s += ",\"residual_rel_std\":";
    append_double(s, c.residual_rel_std);
    s += ",\"alignment_energy\":";
    append_double(s, c.alignment_energy);
    s += ",\"scale_ratio\":";
    append_double(s, c.scale_ratio);
    s += ",\"output_rms\":";
    append_double(s, c.output_rms);
    s += ",\"train_maha_mean\":";
    append_double(s, c.train_maha_mean);
    s += ",\"train_maha_std\":";
    append_double(s, c.train_maha_std);
    s += ",\"ood_maha_threshold\":";
    append_double(s, c.ood_maha_threshold);
    s += ",\"src_mean\":";
    append_vec_d(s, c.src_mean);
    s += ",\"tgt_mean\":";
    append_vec_d(s, c.tgt_mean);
    s += ",\"src_var\":";
    append_vec_d(s, c.src_var);
    s += ",\"map\":";
    append_vec_d(s, c.map);
    s += ",\"singular_values\":";
    append_vec_d(s, c.singular_values);
    s += ",\"dataset_sha\":";
    append_json_string(s, c.dataset_sha);
    s.push_back('}');
    return s;
}

std::string channel_params_sha256(const KvChannelAdapter & c) {
    const std::string json = channel_params_canonical_json(c);
    return sha256_bytes_hex(json.data(), json.size());
}

std::string model_params_canonical_json_impl(const KvBridgeModel & m) {
    std::string s = "{\"schema\":\"cyber-llama-kv-bridge-v1\",\"spec\":{\"src\":";
    append_geometry_json(s, m.spec.src);
    s += ",\"tgt\":";
    append_geometry_json(s, m.spec.tgt);
    s += "},\"config\":";
    append_config_json(s, m.config);
    s += ",\"fit_status\":";
    s += std::to_string(static_cast<int32_t>(m.fit_status));
    s += ",\"calibrated\":";
    append_bool(s, m.calibrated);
    s += ",\"rotary_aligned\":";
    append_bool(s, m.rotary_aligned);
    s += ",\"dataset_sha\":";
    append_json_string(s, m.dataset_sha);
    s += ",\"layers\":[";
    for (size_t i = 0; i < m.layers.size(); ++i) {
        if (i > 0u) {
            s.push_back(',');
        }
        s += "{\"k\":";
        s += channel_params_canonical_json(m.layers[i].k);
        s += ",\"v\":";
        s += channel_params_canonical_json(m.layers[i].v);
        s.push_back('}');
    }
    s += "]}";
    return s;
}

// -----------------------------------------------------------------------------
// Rotary rotation (double working precision)
// -----------------------------------------------------------------------------

void rotate_flat_double(
        std::vector<double> & v,
        uint32_t n_heads,
        uint32_t head_dim,
        uint32_t rotary_dim,
        double rotary_base,
        uint32_t position,
        bool inverse) {
    const uint32_t eff = (rotary_dim == 0u) ? head_dim : rotary_dim;
    if (eff > head_dim) {
        return;
    }
    const uint32_t pairs = eff / 2u;
    if (pairs == 0u || position == 0u) {
        return;
    }
    for (uint32_t h = 0; h < n_heads; ++h) {
        for (uint32_t i = 0; i < pairs; ++i) {
            const double exponent =
                    -2.0 * static_cast<double>(i) / static_cast<double>(eff);
            const double freq = std::pow(rotary_base, exponent);
            double angle = static_cast<double>(position) * freq;
            if (inverse) {
                angle = -angle;
            }
            const double c = std::cos(angle);
            const double s = std::sin(angle);
            const size_t idx = static_cast<size_t>(h) * head_dim + 2u * i;
            const double x0 = v[idx];
            const double x1 = v[idx + 1u];
            v[idx] = x0 * c - x1 * s;
            v[idx + 1u] = x0 * s + x1 * c;
        }
    }
}

// -----------------------------------------------------------------------------
// Dense symmetric eigensolver + general thin SVD
// -----------------------------------------------------------------------------

bool jacobi_eigen_symmetric(
        const std::vector<double> & a_in,
        uint32_t n,
        std::vector<double> & evals,
        std::vector<double> & evecs,
        uint32_t max_sweeps) {
    if (n == 0u || a_in.size() != static_cast<size_t>(n) * n) {
        return false;
    }
    std::vector<double> a = a_in;
    std::vector<double> v(static_cast<size_t>(n) * n, 0.0);
    for (uint32_t i = 0; i < n; ++i) {
        v[static_cast<size_t>(i) * n + i] = 1.0;
    }
    bool converged = false;
    for (uint32_t sweep = 0; sweep < max_sweeps; ++sweep) {
        double off = 0.0;
        double diag_max = 0.0;
        for (uint32_t p = 0; p < n; ++p) {
            const double d = std::fabs(a[static_cast<size_t>(p) * n + p]);
            if (d > diag_max) {
                diag_max = d;
            }
            for (uint32_t q = p + 1u; q < n; ++q) {
                const double apq = a[static_cast<size_t>(p) * n + q];
                off += apq * apq;
            }
        }
        const double tol = 1e-30 * (1.0 + diag_max * diag_max);
        if (off <= tol) {
            converged = true;
            break;
        }
        for (uint32_t p = 0; p + 1u < n; ++p) {
            for (uint32_t q = p + 1u; q < n; ++q) {
                const double apq = a[static_cast<size_t>(p) * n + q];
                if (std::fabs(apq) <= kTiny) {
                    continue;
                }
                const double app = a[static_cast<size_t>(p) * n + p];
                const double aqq = a[static_cast<size_t>(q) * n + q];
                const double tau = (aqq - app) / (2.0 * apq);
                double t = 0.0;
                if (tau == 0.0) {
                    t = 1.0;
                } else {
                    t = (tau > 0.0 ? 1.0 : -1.0) /
                        (std::fabs(tau) + std::sqrt(1.0 + tau * tau));
                }
                const double c = 1.0 / std::sqrt(1.0 + t * t);
                const double s = t * c;
                for (uint32_t k = 0; k < n; ++k) {
                    if (k == p || k == q) {
                        continue;
                    }
                    const double akp = a[static_cast<size_t>(k) * n + p];
                    const double akq = a[static_cast<size_t>(k) * n + q];
                    const double npv = c * akp - s * akq;
                    const double nqv = s * akp + c * akq;
                    a[static_cast<size_t>(k) * n + p] = npv;
                    a[static_cast<size_t>(p) * n + k] = npv;
                    a[static_cast<size_t>(k) * n + q] = nqv;
                    a[static_cast<size_t>(q) * n + k] = nqv;
                }
                a[static_cast<size_t>(p) * n + p] = app - t * apq;
                a[static_cast<size_t>(q) * n + q] = aqq + t * apq;
                a[static_cast<size_t>(p) * n + q] = 0.0;
                a[static_cast<size_t>(q) * n + p] = 0.0;
                for (uint32_t k = 0; k < n; ++k) {
                    const double vkp = v[static_cast<size_t>(k) * n + p];
                    const double vkq = v[static_cast<size_t>(k) * n + q];
                    v[static_cast<size_t>(k) * n + p] = c * vkp - s * vkq;
                    v[static_cast<size_t>(k) * n + q] = s * vkp + c * vkq;
                }
            }
        }
    }
    if (!converged) {
        // Accept only if the residual is already at floating-point noise.
        double off = 0.0;
        double diag_max = 0.0;
        for (uint32_t p = 0; p < n; ++p) {
            const double d = std::fabs(a[static_cast<size_t>(p) * n + p]);
            if (d > diag_max) {
                diag_max = d;
            }
            for (uint32_t q = p + 1u; q < n; ++q) {
                const double apq = a[static_cast<size_t>(p) * n + q];
                off += apq * apq;
            }
        }
        if (off > 1e-20 * (1.0 + diag_max * diag_max)) {
            return false;
        }
    }
    std::vector<uint32_t> idx(n);
    for (uint32_t i = 0; i < n; ++i) {
        idx[i] = i;
    }
    // Read eigenvalues from the diagonal before sorting.
    std::vector<double> diag(n);
    for (uint32_t i = 0; i < n; ++i) {
        diag[i] = a[static_cast<size_t>(i) * n + i];
        if (!std::isfinite(diag[i])) {
            return false;
        }
    }
    std::sort(idx.begin(), idx.end(), [&diag](uint32_t x, uint32_t y) {
        if (diag[x] != diag[y]) {
            return diag[x] > diag[y];
        }
        return x < y;
    });
    evals.assign(n, 0.0);
    evecs.assign(static_cast<size_t>(n) * n, 0.0);
    for (uint32_t j = 0; j < n; ++j) {
        evals[j] = diag[idx[j]];
        for (uint32_t r = 0; r < n; ++r) {
            evecs[static_cast<size_t>(r) * n + j] =
                    v[static_cast<size_t>(r) * n + idx[j]];
        }
    }
    return true;
}

// Thin SVD of row-major M (m x n): M = U diag(S) V^T.
// U is m x k, S is k, V is n x k with k = min(m, n), singular values sorted
// descending. Zero singular directions keep zero U/V columns.
bool svd_general(
        const std::vector<double> & M,
        uint32_t m,
        uint32_t n,
        std::vector<double> & U,
        std::vector<double> & S,
        std::vector<double> & V,
        uint32_t max_sweeps) {
    if (m == 0u || n == 0u || M.size() != static_cast<size_t>(m) * n) {
        return false;
    }
    const uint32_t k = std::min(m, n);
    S.assign(k, 0.0);
    U.assign(static_cast<size_t>(m) * k, 0.0);
    V.assign(static_cast<size_t>(n) * k, 0.0);
    if (m <= n) {
        std::vector<double> G(static_cast<size_t>(m) * m, 0.0);
        for (uint32_t i = 0; i < m; ++i) {
            for (uint32_t j = 0; j <= i; ++j) {
                double acc = 0.0;
                for (uint32_t l = 0; l < n; ++l) {
                    acc += M[static_cast<size_t>(i) * n + l] *
                           M[static_cast<size_t>(j) * n + l];
                }
                G[static_cast<size_t>(i) * m + j] = acc;
                G[static_cast<size_t>(j) * m + i] = acc;
            }
        }
        std::vector<double> evals;
        std::vector<double> Q;
        if (!jacobi_eigen_symmetric(G, m, evals, Q, max_sweeps)) {
            return false;
        }
        for (uint32_t j = 0; j < k; ++j) {
            const double s = std::sqrt(std::max(0.0, evals[j]));
            S[j] = s;
            for (uint32_t i = 0; i < m; ++i) {
                U[static_cast<size_t>(i) * k + j] =
                        Q[static_cast<size_t>(i) * m + j];
            }
        }
        for (uint32_t j = 0; j < k; ++j) {
            if (S[j] <= kTiny) {
                continue;
            }
            for (uint32_t l = 0; l < n; ++l) {
                double acc = 0.0;
                for (uint32_t i = 0; i < m; ++i) {
                    acc += M[static_cast<size_t>(i) * n + l] *
                           U[static_cast<size_t>(i) * k + j];
                }
                V[static_cast<size_t>(l) * k + j] = acc / S[j];
            }
        }
    } else {
        std::vector<double> G(static_cast<size_t>(n) * n, 0.0);
        for (uint32_t i = 0; i < n; ++i) {
            for (uint32_t j = 0; j <= i; ++j) {
                double acc = 0.0;
                for (uint32_t l = 0; l < m; ++l) {
                    acc += M[static_cast<size_t>(l) * n + i] *
                           M[static_cast<size_t>(l) * n + j];
                }
                G[static_cast<size_t>(i) * n + j] = acc;
                G[static_cast<size_t>(j) * n + i] = acc;
            }
        }
        std::vector<double> evals;
        std::vector<double> Q;
        if (!jacobi_eigen_symmetric(G, n, evals, Q, max_sweeps)) {
            return false;
        }
        for (uint32_t j = 0; j < k; ++j) {
            const double s = std::sqrt(std::max(0.0, evals[j]));
            S[j] = s;
            for (uint32_t l = 0; l < n; ++l) {
                V[static_cast<size_t>(l) * k + j] =
                        Q[static_cast<size_t>(l) * n + j];
            }
        }
        for (uint32_t j = 0; j < k; ++j) {
            if (S[j] <= kTiny) {
                continue;
            }
            for (uint32_t i = 0; i < m; ++i) {
                double acc = 0.0;
                for (uint32_t l = 0; l < n; ++l) {
                    acc += M[static_cast<size_t>(i) * n + l] *
                           V[static_cast<size_t>(l) * k + j];
                }
                U[static_cast<size_t>(i) * k + j] = acc / S[j];
            }
        }
    }
    if (!all_finite_f64(S) || !all_finite_f64(U) || !all_finite_f64(V)) {
        return false;
    }
    return true;
}

bool svd_singular_values_desc(
        const std::vector<double> & M,
        uint32_t m,
        uint32_t n,
        uint32_t max_sweeps,
        std::vector<double> & S) {
    std::vector<double> U, V;
    return svd_general(M, m, n, U, S, V, max_sweeps);
}

// -----------------------------------------------------------------------------
// Fit helpers
// -----------------------------------------------------------------------------

void reset_model(
        KvBridgeModel & out,
        const KvBridgeSpec & spec,
        const KvAdapterConfig & cfg,
        KvBridgeStatus status) {
    out = KvBridgeModel();
    out.spec = spec;
    out.config = cfg;
    out.fit_status = status;
    out.calibrated = false;
    out.rotary_aligned = false;
}

void reset_channel(
        KvChannelAdapter & out,
        uint32_t src_w,
        uint32_t tgt_w,
        KvBridgeStatus status) {
    out = KvChannelAdapter();
    out.fit_status = status;
    out.src_width = src_w;
    out.tgt_width = tgt_w;
}

struct DevicePair {
    std::vector<double> src; // n_pairs * src_width (processed)
    std::vector<double> tgt; // n_pairs * tgt_width (processed)
};

bool prepare_training_channel(
        const std::vector<float> & src_f,
        const std::vector<float> & tgt_f,
        uint32_t n_pairs,
        uint32_t src_w,
        uint32_t tgt_w,
        const KvGeometry & src_geo,
        const KvGeometry & tgt_geo,
        bool is_key,
        bool rotary_align,
        const std::vector<uint32_t> & positions,
        DevicePair & out) {
    out.src.assign(static_cast<size_t>(n_pairs) * src_w, 0.0);
    out.tgt.assign(static_cast<size_t>(n_pairs) * tgt_w, 0.0);
    for (size_t i = 0; i < src_f.size(); ++i) {
        out.src[i] = static_cast<double>(src_f[i]);
    }
    for (size_t i = 0; i < tgt_f.size(); ++i) {
        out.tgt[i] = static_cast<double>(tgt_f[i]);
    }
    if (is_key && rotary_align) {
        for (uint32_t p = 0; p < n_pairs; ++p) {
            std::vector<double> s(
                    out.src.begin() + static_cast<size_t>(p) * src_w,
                    out.src.begin() + static_cast<size_t>(p + 1u) * src_w);
            std::vector<double> t(
                    out.tgt.begin() + static_cast<size_t>(p) * tgt_w,
                    out.tgt.begin() + static_cast<size_t>(p + 1u) * tgt_w);
            const uint32_t pos = (positions.empty()) ? p : positions[p];
            rotate_flat_double(s, src_geo.n_heads, src_geo.head_dim,
                               src_geo.rotary_dim, src_geo.rotary_base, pos,
                               true);
            rotate_flat_double(t, tgt_geo.n_heads, tgt_geo.head_dim,
                               tgt_geo.rotary_dim, tgt_geo.rotary_base, pos,
                               true);
            std::copy(s.begin(), s.end(), out.src.begin() +
                      static_cast<size_t>(p) * src_w);
            std::copy(t.begin(), t.end(), out.tgt.begin() +
                      static_cast<size_t>(p) * tgt_w);
        }
    }
    return all_finite_f64(out.src) && all_finite_f64(out.tgt);
}

std::string dataset_fingerprint(
        const std::vector<float> & src_f,
        const std::vector<float> & tgt_f,
        uint32_t n_pairs,
        uint32_t src_w,
        uint32_t tgt_w,
        const std::vector<uint32_t> & positions) {
    Sha256Ctx ctx;
    ctx.update_u32(n_pairs);
    ctx.update_u32(src_w);
    ctx.update_u32(tgt_w);
    ctx.update_u32(static_cast<uint32_t>(positions.size()));
    for (size_t i = 0; i < src_f.size(); ++i) {
        ctx.update_f32(src_f[i]);
    }
    for (size_t i = 0; i < tgt_f.size(); ++i) {
        ctx.update_f32(tgt_f[i]);
    }
    for (size_t i = 0; i < positions.size(); ++i) {
        ctx.update_u32(positions[i]);
    }
    return sha256_ctx_hex(ctx);
}

KvBridgeStatus fit_channel(
        const std::vector<float> & src_f,
        const std::vector<float> & tgt_f,
        uint32_t n_pairs,
        uint32_t src_w,
        uint32_t tgt_w,
        const KvBridgeSpec & spec,
        const KvAdapterConfig & cfg,
        bool is_key,
        const std::vector<uint32_t> & positions,
        KvChannelAdapter & out) {
    reset_channel(out, src_w, tgt_w, KvBridgeStatus::NotCalibrated);

    DevicePair data;
    if (!prepare_training_channel(src_f, tgt_f, n_pairs, src_w, tgt_w,
                                  spec.src, spec.tgt, is_key,
                                  cfg.rotary_align, positions, data)) {
        out.fit_status = KvBridgeStatus::NonFiniteInput;
        return out.fit_status;
    }

    std::vector<double> src_mean(src_w, 0.0);
    std::vector<double> tgt_mean(tgt_w, 0.0);
    for (uint32_t p = 0; p < n_pairs; ++p) {
        for (uint32_t a = 0; a < src_w; ++a) {
            src_mean[a] += data.src[static_cast<size_t>(p) * src_w + a];
        }
        for (uint32_t b = 0; b < tgt_w; ++b) {
            tgt_mean[b] += data.tgt[static_cast<size_t>(p) * tgt_w + b];
        }
    }
    const double inv_n = 1.0 / static_cast<double>(n_pairs);
    for (double & x : src_mean) {
        x *= inv_n;
    }
    for (double & x : tgt_mean) {
        x *= inv_n;
    }
    normalize_zero(src_mean);
    normalize_zero(tgt_mean);

    std::vector<double> src_var(src_w, 0.0);
    for (uint32_t p = 0; p < n_pairs; ++p) {
        for (uint32_t a = 0; a < src_w; ++a) {
            const double d = data.src[static_cast<size_t>(p) * src_w + a] -
                             src_mean[a];
            src_var[a] += d * d;
        }
    }
    double src_energy = 0.0;
    double tgt_energy = 0.0;
    for (uint32_t a = 0; a < src_w; ++a) {
        src_var[a] *= inv_n;
        src_energy += src_var[a];
        if (src_var[a] < kVarFloor) {
            src_var[a] = kVarFloor;
        }
    }
    for (uint32_t p = 0; p < n_pairs; ++p) {
        for (uint32_t b = 0; b < tgt_w; ++b) {
            const double d = data.tgt[static_cast<size_t>(p) * tgt_w + b] -
                             tgt_mean[b];
            tgt_energy += d * d;
        }
    }
    tgt_energy *= inv_n;
    if (!(src_energy > kTiny) || !(tgt_energy > kTiny) ||
        !std::isfinite(src_energy) || !std::isfinite(tgt_energy)) {
        out.fit_status = KvBridgeStatus::Degenerate;
        return out.fit_status;
    }

    // A = Xc^T Xc / n (src x src), B = Xc^T Yc / n (src x tgt)
    std::vector<double> A(static_cast<size_t>(src_w) * src_w, 0.0);
    std::vector<double> B(static_cast<size_t>(src_w) * tgt_w, 0.0);
    for (uint32_t p = 0; p < n_pairs; ++p) {
        const size_t so = static_cast<size_t>(p) * src_w;
        const size_t to = static_cast<size_t>(p) * tgt_w;
        for (uint32_t a = 0; a < src_w; ++a) {
            const double xa = data.src[so + a] - src_mean[a];
            if (xa == 0.0) {
                continue;
            }
            for (uint32_t b = 0; b < tgt_w; ++b) {
                B[static_cast<size_t>(a) * tgt_w + b] +=
                        xa * (data.tgt[to + b] - tgt_mean[b]);
            }
            for (uint32_t a2 = 0; a2 <= a; ++a2) {
                const double xa2 = data.src[so + a2] - src_mean[a2];
                const double prod = xa * xa2;
                A[static_cast<size_t>(a) * src_w + a2] += prod;
                if (a2 != a) {
                    A[static_cast<size_t>(a2) * src_w + a] += prod;
                }
            }
        }
    }
    for (double & x : A) {
        x *= inv_n;
    }
    for (double & x : B) {
        x *= inv_n;
    }

    std::vector<double> map(static_cast<size_t>(tgt_w) * src_w, 0.0);
    std::vector<double> singular_values;
    uint32_t rank = 0;

    double used_ridge_lambda = 0.0;
    if (cfg.method == KvAdapterMethod::LowRankProcrustes) {
        // Fit a regularized linear adapter, then keep its rank-r truncated
        // SVD (orthogonal Procrustes polar factors with optimal gains).
        const double lambda =
                (cfg.ridge_lambda > 0.0) ? cfg.ridge_lambda : 1e-6;
        used_ridge_lambda = lambda;
        std::vector<double> evals, Q;
        if (!jacobi_eigen_symmetric(A, src_w, evals, Q,
                                    cfg.max_jacobi_sweeps)) {
            out.fit_status = KvBridgeStatus::Degenerate;
            return out.fit_status;
        }
        std::vector<double> inv(src_w, 0.0);
        uint32_t kept = 0;
        for (uint32_t j = 0; j < src_w; ++j) {
            const double denom = evals[j] + lambda;
            if (denom > kTiny && std::isfinite(denom)) {
                inv[j] = 1.0 / denom;
                ++kept;
            }
        }
        if (kept == 0u) {
            out.fit_status = KvBridgeStatus::Degenerate;
            return out.fit_status;
        }
        std::vector<double> base(static_cast<size_t>(tgt_w) * src_w, 0.0);
        std::vector<double> T(static_cast<size_t>(src_w) * tgt_w, 0.0);
        for (uint32_t j = 0; j < src_w; ++j) {
            for (uint32_t b = 0; b < tgt_w; ++b) {
                double acc = 0.0;
                for (uint32_t a = 0; a < src_w; ++a) {
                    acc += Q[static_cast<size_t>(a) * src_w + j] *
                           B[static_cast<size_t>(a) * tgt_w + b];
                }
                T[static_cast<size_t>(j) * tgt_w + b] = acc * inv[j];
            }
        }
        for (uint32_t a = 0; a < src_w; ++a) {
            for (uint32_t b = 0; b < tgt_w; ++b) {
                double acc = 0.0;
                for (uint32_t j = 0; j < src_w; ++j) {
                    acc += Q[static_cast<size_t>(a) * src_w + j] *
                           T[static_cast<size_t>(j) * tgt_w + b];
                }
                base[static_cast<size_t>(b) * src_w + a] = acc;
            }
        }
        std::vector<double> U, S, V;
        if (!svd_general(base, tgt_w, src_w, U, S, V,
                         cfg.max_jacobi_sweeps)) {
            out.fit_status = KvBridgeStatus::Degenerate;
            return out.fit_status;
        }
        const uint32_t k = static_cast<uint32_t>(S.size());
        const double s_max = (k > 0u) ? S[0] : 0.0;
        if (!(s_max > kTiny)) {
            out.fit_status = KvBridgeStatus::Degenerate;
            return out.fit_status;
        }
        uint32_t effective = 0;
        for (uint32_t i = 0; i < k; ++i) {
            if (S[i] > cfg.rank_tolerance * s_max) {
                effective = i + 1u;
            }
        }
        if (effective == 0u) {
            out.fit_status = KvBridgeStatus::Degenerate;
            return out.fit_status;
        }
        const uint32_t r = std::min(cfg.max_rank, effective);
        if (r == 0u) {
            out.fit_status = KvBridgeStatus::RankInvalid;
            return out.fit_status;
        }
        double total_e = 0.0;
        double kept_e = 0.0;
        for (uint32_t i = 0; i < k; ++i) {
            total_e += S[i] * S[i];
            if (i < r) {
                kept_e += S[i] * S[i];
            }
        }
        if (!(total_e > kTiny)) {
            out.fit_status = KvBridgeStatus::Degenerate;
            return out.fit_status;
        }
        const double retained = kept_e / total_e;
        if (cfg.min_retained_energy > 0.0 &&
            retained + 1e-12 < cfg.min_retained_energy) {
            out.fit_status = KvBridgeStatus::RankInvalid;
            return out.fit_status;
        }
        for (uint32_t b = 0; b < tgt_w; ++b) {
            for (uint32_t a = 0; a < src_w; ++a) {
                double acc = 0.0;
                for (uint32_t j = 0; j < r; ++j) {
                    acc += U[static_cast<size_t>(b) * k + j] * S[j] *
                           V[static_cast<size_t>(a) * k + j];
                }
                map[static_cast<size_t>(b) * src_w + a] = acc;
            }
        }
        singular_values.assign(S.begin(), S.begin() + r);
        rank = r;
    } else {
        std::vector<double> evals, Q;
        if (!jacobi_eigen_symmetric(A, src_w, evals, Q,
                                    cfg.max_jacobi_sweeps)) {
            out.fit_status = KvBridgeStatus::Degenerate;
            return out.fit_status;
        }
        std::vector<double> inv(src_w, 0.0);
        uint32_t kept = 0;
        if (cfg.method == KvAdapterMethod::Ridge) {
            used_ridge_lambda = cfg.ridge_lambda;
            for (uint32_t j = 0; j < src_w; ++j) {
                const double denom = evals[j] + cfg.ridge_lambda;
                if (denom > kTiny && std::isfinite(denom)) {
                    inv[j] = 1.0 / denom;
                    ++kept;
                }
            }
        } else {
            const double max_e = (src_w > 0u) ? evals[0] : 0.0;
            if (!(max_e > kTiny)) {
                out.fit_status = KvBridgeStatus::Degenerate;
                return out.fit_status;
            }
            const double cut = cfg.rank_tolerance * max_e;
            for (uint32_t j = 0; j < src_w; ++j) {
                if (evals[j] > cut && evals[j] > kTiny) {
                    inv[j] = 1.0 / evals[j];
                    ++kept;
                }
            }
        }
        if (kept == 0u) {
            out.fit_status = KvBridgeStatus::Degenerate;
            return out.fit_status;
        }
        // T = Q^T B (src x tgt)
        std::vector<double> T(static_cast<size_t>(src_w) * tgt_w, 0.0);
        for (uint32_t j = 0; j < src_w; ++j) {
            for (uint32_t b = 0; b < tgt_w; ++b) {
                double acc = 0.0;
                for (uint32_t a = 0; a < src_w; ++a) {
                    acc += Q[static_cast<size_t>(a) * src_w + j] *
                           B[static_cast<size_t>(a) * tgt_w + b];
                }
                T[static_cast<size_t>(j) * tgt_w + b] = acc * inv[j];
            }
        }
        // Z = Q T (src x tgt), map = Z^T (tgt x src)
        for (uint32_t a = 0; a < src_w; ++a) {
            for (uint32_t b = 0; b < tgt_w; ++b) {
                double acc = 0.0;
                for (uint32_t j = 0; j < src_w; ++j) {
                    acc += Q[static_cast<size_t>(a) * src_w + j] *
                           T[static_cast<size_t>(j) * tgt_w + b];
                }
                map[static_cast<size_t>(b) * src_w + a] = acc;
            }
        }
        std::vector<double> S;
        if (!svd_singular_values_desc(map, tgt_w, src_w,
                                      cfg.max_jacobi_sweeps, S)) {
            out.fit_status = KvBridgeStatus::Degenerate;
            return out.fit_status;
        }
        const uint32_t k = static_cast<uint32_t>(S.size());
        const double s_max = (k > 0u) ? S[0] : 0.0;
        if (!(s_max > kTiny)) {
            out.fit_status = KvBridgeStatus::Degenerate;
            return out.fit_status;
        }
        uint32_t effective = 0;
        for (uint32_t i = 0; i < k; ++i) {
            if (S[i] > cfg.rank_tolerance * s_max) {
                effective = i + 1u;
            }
        }
        if (effective == 0u) {
            out.fit_status = KvBridgeStatus::Degenerate;
            return out.fit_status;
        }
        singular_values.assign(S.begin(), S.begin() + effective);
        rank = effective;
    }

    normalize_zero(map);
    if (!all_finite_f64(map) || rank == 0u ||
        singular_values.size() != rank) {
        out.fit_status = KvBridgeStatus::Degenerate;
        return out.fit_status;
    }

    // Residual / quality / scale validation.
    double err2 = 0.0;
    double den = 0.0;
    double max_train_maha = 0.0;
    double maha_sum = 0.0;
    double maha_sq_sum = 0.0;
    std::vector<double> per_sample_rel;
    per_sample_rel.reserve(n_pairs);
    const double sample_scale = std::sqrt(tgt_energy / n_pairs);
    for (uint32_t p = 0; p < n_pairs; ++p) {
        const size_t so = static_cast<size_t>(p) * src_w;
        const size_t to = static_cast<size_t>(p) * tgt_w;
        double e2 = 0.0;
        double d2 = 0.0;
        for (uint32_t b = 0; b < tgt_w; ++b) {
            double pred = tgt_mean[b];
            for (uint32_t a = 0; a < src_w; ++a) {
                pred += map[static_cast<size_t>(b) * src_w + a] *
                        (data.src[so + a] - src_mean[a]);
            }
            const double diff = pred - data.tgt[to + b];
            e2 += diff * diff;
            const double yc = data.tgt[to + b] - tgt_mean[b];
            d2 += yc * yc;
        }
        err2 += e2;
        den += d2;
        per_sample_rel.push_back(
                std::sqrt(e2) / (sample_scale + kTiny));
        double maha = 0.0;
        for (uint32_t a = 0; a < src_w; ++a) {
            const double z = data.src[so + a] - src_mean[a];
            maha += z * z / src_var[a];
        }
        maha /= static_cast<double>(src_w);
        if (maha > max_train_maha) {
            max_train_maha = maha;
        }
        maha_sum += maha;
        maha_sq_sum += maha * maha;
    }
    if (!(den > kTiny)) {
        out.fit_status = KvBridgeStatus::Degenerate;
        return out.fit_status;
    }
    const double residual_rel = std::sqrt(err2 / den);
    if (!std::isfinite(residual_rel) || residual_rel < 0.0) {
        out.fit_status = KvBridgeStatus::Degenerate;
        return out.fit_status;
    }
    const double maha_mean = maha_sum * inv_n;
    const double maha_var = std::max(
            0.0, maha_sq_sum * inv_n - maha_mean * maha_mean);
    const double maha_std = std::sqrt(maha_var);
    const double threshold = std::max(
            maha_mean + cfg.ood_sigma * maha_std,
            max_train_maha * 1.05 + 1e-6);

    double rel_mean = 0.0;
    double rel_sq = 0.0;
    for (double r : per_sample_rel) {
        rel_mean += r;
        rel_sq += r * r;
    }
    rel_mean *= inv_n;
    rel_sq *= inv_n;
    const double rel_std = std::sqrt(std::max(0.0, rel_sq - rel_mean * rel_mean));

    const double src_rms = std::sqrt(src_energy / src_w);
    const double tgt_rms = std::sqrt(tgt_energy / tgt_w);
    if (!(src_rms > kTiny) || !(tgt_rms > kTiny)) {
        out.fit_status = KvBridgeStatus::Degenerate;
        return out.fit_status;
    }
    const double scale_ratio = tgt_rms / src_rms;
    if (!std::isfinite(scale_ratio) || scale_ratio <= 0.0 ||
        scale_ratio < cfg.min_scale_ratio ||
        scale_ratio > cfg.max_scale_ratio) {
        out.fit_status = KvBridgeStatus::ScaleInvalid;
        return out.fit_status;
    }

    out.fit_status = KvBridgeStatus::Ok;
    out.calibrated = true;
    out.src_width = src_w;
    out.tgt_width = tgt_w;
    out.rank = rank;
    out.pairs = n_pairs;
    out.ridge_lambda = used_ridge_lambda;
    out.residual_rel_rms = residual_rel;
    out.residual_rel_std = rel_std;
    out.alignment_energy = clamp_unit(1.0 - residual_rel * residual_rel);
    out.scale_ratio = scale_ratio;
    out.output_rms = tgt_rms;
    out.train_maha_mean = maha_mean;
    out.train_maha_std = maha_std;
    out.ood_maha_threshold = threshold;
    out.src_mean = src_mean;
    out.tgt_mean = tgt_mean;
    out.src_var = src_var;
    out.map = map;
    out.singular_values = singular_values;
    out.dataset_sha = dataset_fingerprint(
            src_f, tgt_f, n_pairs, src_w, tgt_w, positions);
    out.params_sha = channel_params_sha256(out);
    return KvBridgeStatus::Ok;
}

// -----------------------------------------------------------------------------
// Verification of adapter channels
// -----------------------------------------------------------------------------

KvBridgeStatus verify_channel(
        const KvChannelAdapter & c,
        uint32_t expected_src_w,
        uint32_t expected_tgt_w,
        const KvAdapterConfig & cfg) {
    if (!c.calibrated || c.fit_status != KvBridgeStatus::Ok) {
        return KvBridgeStatus::NotCalibrated;
    }
    if (c.src_width != expected_src_w || c.tgt_width != expected_tgt_w) {
        return KvBridgeStatus::ShapeMismatch;
    }
    if (c.src_width == 0u || c.tgt_width == 0u ||
        c.src_width > kKvBridgeMaxWidth ||
        c.tgt_width > kKvBridgeMaxWidth) {
        return KvBridgeStatus::ShapeMismatch;
    }
    const uint64_t map_n = static_cast<uint64_t>(c.src_width) * c.tgt_width;
    if (map_n == 0u || map_n > kKvBridgeMaxMapElements) {
        return KvBridgeStatus::ShapeMismatch;
    }
    if (c.map.size() != static_cast<size_t>(map_n)) {
        return KvBridgeStatus::ShapeMismatch;
    }
    if (c.src_mean.size() != c.src_width ||
        c.src_var.size() != c.src_width ||
        c.tgt_mean.size() != c.tgt_width) {
        return KvBridgeStatus::ShapeMismatch;
    }
    if (c.rank == 0u ||
        c.rank > std::min(c.src_width, c.tgt_width)) {
        return KvBridgeStatus::RankInvalid;
    }
    if (cfg.method == KvAdapterMethod::LowRankProcrustes &&
        c.rank > cfg.max_rank) {
        return KvBridgeStatus::RankInvalid;
    }
    if (c.singular_values.size() != c.rank) {
        return KvBridgeStatus::RankInvalid;
    }
    if (!all_finite_f64(c.src_mean) || !all_finite_f64(c.tgt_mean) ||
        !all_finite_f64(c.src_var) || !all_finite_f64(c.map) ||
        !all_finite_f64(c.singular_values)) {
        return KvBridgeStatus::NonFiniteInput;
    }
    for (double v : c.src_var) {
        if (!(v > 0.0) || !std::isfinite(v)) {
            return KvBridgeStatus::ScaleInvalid;
        }
    }
    for (uint32_t i = 0; i < c.rank; ++i) {
        const double sv = c.singular_values[i];
        if (!(sv > 0.0) || !std::isfinite(sv)) {
            return KvBridgeStatus::RankInvalid;
        }
        if (i > 0u && sv > c.singular_values[i - 1u]) {
            return KvBridgeStatus::RankInvalid;
        }
    }
    if (!std::isfinite(c.scale_ratio) || !(c.scale_ratio > 0.0) ||
        c.scale_ratio < cfg.min_scale_ratio ||
        c.scale_ratio > cfg.max_scale_ratio) {
        return KvBridgeStatus::ScaleInvalid;
    }
    if (!std::isfinite(c.output_rms) || !(c.output_rms > 0.0)) {
        return KvBridgeStatus::ScaleInvalid;
    }
    if (!std::isfinite(c.residual_rel_rms) ||
        !std::isfinite(c.residual_rel_std) ||
        !std::isfinite(c.alignment_energy) ||
        !std::isfinite(c.train_maha_mean) ||
        !std::isfinite(c.train_maha_std) ||
        !std::isfinite(c.ood_maha_threshold) ||
        !std::isfinite(c.ridge_lambda) ||
        !std::isfinite(c.pairs)) {
        return KvBridgeStatus::NonFiniteInput;
    }
    if (!is_hex64(c.dataset_sha)) {
        return KvBridgeStatus::TamperDetected;
    }
    const std::string expect = channel_params_sha256(c);
    if (c.params_sha != expect) {
        return KvBridgeStatus::TamperDetected;
    }
    return KvBridgeStatus::Ok;
}

// -----------------------------------------------------------------------------
// Runtime mapping / confidence internals
// -----------------------------------------------------------------------------

bool convert_source(
        const float * src,
        uint32_t src_width,
        std::vector<double> & out) {
    if (src == nullptr) {
        return false;
    }
    out.assign(src_width, 0.0);
    for (uint32_t i = 0; i < src_width; ++i) {
        if (!std::isfinite(src[i])) {
            return false;
        }
        out[i] = static_cast<double>(src[i]);
    }
    return true;
}

void apply_prepared_rotary_source(
        const KvBridgeModel & model,
        bool is_key,
        uint32_t position,
        std::vector<double> & x) {
    if (is_key && model.rotary_aligned) {
        rotate_flat_double(x, model.spec.src.n_heads, model.spec.src.head_dim,
                           model.spec.src.rotary_dim,
                           model.spec.src.rotary_base, position, true);
    }
}

void apply_prepared_rotary_target(
        const KvBridgeModel & model,
        bool is_key,
        uint32_t position,
        std::vector<double> & y) {
    if (is_key && model.rotary_aligned) {
        rotate_flat_double(y, model.spec.tgt.n_heads, model.spec.tgt.head_dim,
                           model.spec.tgt.rotary_dim,
                           model.spec.tgt.rotary_base, position, false);
    }
}

void map_prepared_centered(
        const KvChannelAdapter & a,
        const std::vector<double> & x,
        std::vector<double> & y) {
    y.assign(a.tgt_width, 0.0);
    for (uint32_t b = 0; b < a.tgt_width; ++b) {
        double acc = a.tgt_mean[b];
        const size_t ro = static_cast<size_t>(b) * a.src_width;
        for (uint32_t s = 0; s < a.src_width; ++s) {
            acc += a.map[ro + s] * (x[s] - a.src_mean[s]);
        }
        y[b] = acc;
    }
    normalize_zero(y);
}

void compute_confidence(
        const KvChannelAdapter & a,
        const std::vector<double> & prepared_x,
        KvTransferConfidence & out) {
    double maha = 0.0;
    for (uint32_t i = 0; i < a.src_width; ++i) {
        const double z = prepared_x[i] - a.src_mean[i];
        maha += z * z / a.src_var[i];
    }
    maha /= static_cast<double>(a.src_width);
    out.status = KvBridgeStatus::Ok;
    out.mahalanobis = maha;
    out.ood_threshold = a.ood_maha_threshold;
    out.in_distribution = (maha <= a.ood_maha_threshold);
    const double width = a.ood_maha_threshold - a.train_maha_mean;
    double in_factor = 1.0;
    if (width > 1e-12) {
        const double ratio = (maha - a.train_maha_mean) / width;
        if (ratio > 0.0) {
            in_factor = std::exp(-0.5 * ratio * ratio);
        }
    } else if (!out.in_distribution) {
        in_factor = 0.0;
    }
    const double fit_factor = 1.0 / (1.0 + std::max(0.0, a.residual_rel_rms));
    out.confidence = clamp_unit(in_factor * fit_factor);
    out.expected_rel_residual = a.residual_rel_rms;
}

// -----------------------------------------------------------------------------
// Controls / evaluation internals
// -----------------------------------------------------------------------------

std::vector<double> build_matched_random_map(
        const KvChannelAdapter & a,
        uint64_t seed) {
    std::vector<double> r(static_cast<size_t>(a.tgt_width) * a.src_width, 0.0);
    double norm2 = 0.0;
    uint64_t state = seed | 1u;
    auto next_unit = [&state]() -> double {
        state = state * 6364136223846793005ULL + 1442695040888963407ULL;
        return static_cast<double>(state >> 11) *
               (1.0 / 9007199254740992.0);
    };
    for (size_t i = 0; i < r.size(); ++i) {
        // Symmetric deterministic uniform values centered at zero.
        const double v = next_unit() * 2.0 - 1.0;
        r[i] = v;
        norm2 += v * v;
    }
    double map_norm2 = 0.0;
    for (double v : a.map) {
        map_norm2 += v * v;
    }
    const double target_norm = std::sqrt(map_norm2);
    if (norm2 > kTiny && target_norm > kTiny) {
        const double scale = target_norm / std::sqrt(norm2);
        for (double & v : r) {
            v *= scale;
        }
    }
    return r;
}

void map_with_matrix(
        const KvChannelAdapter & a,
        const std::vector<double> & mat,
        const std::vector<double> & x,
        std::vector<double> & y) {
    y.assign(a.tgt_width, 0.0);
    for (uint32_t b = 0; b < a.tgt_width; ++b) {
        double acc = a.tgt_mean[b];
        const size_t ro = static_cast<size_t>(b) * a.src_width;
        for (uint32_t s = 0; s < a.src_width; ++s) {
            acc += mat[ro + s] * (x[s] - a.src_mean[s]);
        }
        y[b] = acc;
    }
}

void no_transfer_map(
        const KvChannelAdapter & a,
        const std::vector<double> & x,
        std::vector<double> & y) {
    y.assign(a.tgt_width, 0.0);
    const uint32_t n = std::min(a.src_width, a.tgt_width);
    for (uint32_t i = 0; i < n; ++i) {
        y[i] = x[i];
    }
}

double attention_proxy_error(
        const std::vector<double> & true_k,
        const std::vector<double> & true_v,
        const std::vector<double> & pred_k,
        const std::vector<double> & pred_v,
        uint32_t n_tokens,
        const KvGeometry & tgt_geo,
        bool & ok) {
    ok = false;
    const uint32_t width = kv_geometry_width(tgt_geo);
    const uint32_t H = tgt_geo.n_heads;
    const uint32_t D = tgt_geo.head_dim;
    if (H == 0u || D == 0u || width == 0u ||
        true_k.size() != static_cast<size_t>(n_tokens) * width) {
        return 0.0;
    }
    const double inv_sqrt_d = 1.0 / std::sqrt(static_cast<double>(D));
    double err2 = 0.0;
    double den = 0.0;
    std::vector<double> scores(n_tokens, 0.0);
    for (uint32_t p = 0; p < n_tokens; ++p) {
        for (uint32_t h = 0; h < H; ++h) {
            const size_t qoff = static_cast<size_t>(p) * width +
                                static_cast<size_t>(h) * D;
            double max_score = -std::numeric_limits<double>::infinity();
            for (uint32_t j = 0; j < n_tokens; ++j) {
                const size_t koff = static_cast<size_t>(j) * width +
                                    static_cast<size_t>(h) * D;
                double dot = 0.0;
                for (uint32_t d = 0; d < D; ++d) {
                    dot += true_k[qoff + d] * true_k[koff + d];
                }
                const double sc = dot * inv_sqrt_d;
                scores[j] = sc;
                if (sc > max_score) {
                    max_score = sc;
                }
            }
            double sum_exp = 0.0;
            for (uint32_t j = 0; j < n_tokens; ++j) {
                scores[j] = std::exp(scores[j] - max_score);
                sum_exp += scores[j];
            }
            if (!(sum_exp > kTiny) || !std::isfinite(sum_exp)) {
                return 0.0;
            }
            std::vector<double> out_true(D, 0.0);
            std::vector<double> out_pred(D, 0.0);
            for (uint32_t j = 0; j < n_tokens; ++j) {
                const double w = scores[j] / sum_exp;
                const size_t koff = static_cast<size_t>(j) * width +
                                    static_cast<size_t>(h) * D;
                // Q = true target K, V = true vs predicted V; keys in the
                // score above use true K and predicted K respectively below.
                for (uint32_t d = 0; d < D; ++d) {
                    out_true[d] += w * true_v[koff + d];
                }
            }
            // Recompute predicted attention weights using predicted K against
            // the same true query, then weighted predicted V.
            double max_p = -std::numeric_limits<double>::infinity();
            for (uint32_t j = 0; j < n_tokens; ++j) {
                const size_t koff = static_cast<size_t>(j) * width +
                                    static_cast<size_t>(h) * D;
                double dot = 0.0;
                for (uint32_t d = 0; d < D; ++d) {
                    dot += true_k[qoff + d] * pred_k[koff + d];
                }
                const double sc = dot * inv_sqrt_d;
                scores[j] = sc;
                if (sc > max_p) {
                    max_p = sc;
                }
            }
            double sum_p = 0.0;
            for (uint32_t j = 0; j < n_tokens; ++j) {
                scores[j] = std::exp(scores[j] - max_p);
                sum_p += scores[j];
            }
            if (!(sum_p > kTiny) || !std::isfinite(sum_p)) {
                return 0.0;
            }
            for (uint32_t j = 0; j < n_tokens; ++j) {
                const double w = scores[j] / sum_p;
                const size_t koff = static_cast<size_t>(j) * width +
                                    static_cast<size_t>(h) * D;
                for (uint32_t d = 0; d < D; ++d) {
                    out_pred[d] += w * pred_v[koff + d];
                }
            }
            for (uint32_t d = 0; d < D; ++d) {
                const double diff = out_pred[d] - out_true[d];
                err2 += diff * diff;
                den += out_true[d] * out_true[d];
            }
        }
    }
    if (!(den > kTiny) || !std::isfinite(err2) || !std::isfinite(den)) {
        return 0.0;
    }
    ok = true;
    return std::sqrt(err2 / den);
}

// -----------------------------------------------------------------------------
// Provenance / hashing helpers
// -----------------------------------------------------------------------------

std::string hash_input_request(
        const KvTransferRequest & req,
        uint32_t src_width) {
    Sha256Ctx ctx;
    ctx.update_u32(req.layer);
    ctx.update_u32(req.n_tokens);
    ctx.update_u32(static_cast<uint32_t>(req.mode));
    ctx.update_u32(src_width);
    ctx.update_u32(static_cast<uint32_t>(req.positions.size()));
    for (float v : req.src_k) {
        ctx.update_f32(v);
    }
    for (float v : req.src_v) {
        ctx.update_f32(v);
    }
    for (uint32_t p : req.positions) {
        ctx.update_u32(p);
    }
    return sha256_ctx_hex(ctx);
}

std::string hash_output_buffers(
        const std::vector<float> & k,
        const std::vector<float> & v,
        uint32_t tgt_width) {
    Sha256Ctx ctx;
    ctx.update_u32(tgt_width);
    ctx.update_u32(static_cast<uint32_t>(k.size()));
    ctx.update_u32(static_cast<uint32_t>(v.size()));
    for (float x : k) {
        ctx.update_f32(x);
    }
    for (float x : v) {
        ctx.update_f32(x);
    }
    return sha256_ctx_hex(ctx);
}

std::string provenance_preimage_json(const KvProvenance & p) {
    std::string s = "{\"mode\":";
    s += std::to_string(static_cast<uint32_t>(p.mode));
    s += ",\"grafted\":";
    append_bool(s, p.grafted);
    s += ",\"forked\":";
    append_bool(s, p.forked);
    s += ",\"fallback\":";
    append_bool(s, p.fallback);
    s += ",\"fallback_action\":";
    s += std::to_string(static_cast<uint32_t>(p.fallback_action));
    s += ",\"layer\":";
    s += std::to_string(p.layer);
    s += ",\"n_tokens\":";
    s += std::to_string(p.n_tokens);
    s += ",\"position_start\":";
    s += std::to_string(p.position_start);
    s += ",\"source_session\":";
    append_json_string(s, p.source_session);
    s += ",\"target_session\":";
    append_json_string(s, p.target_session);
    s += ",\"source_isolation_domain\":";
    append_json_string(s, p.source_isolation_domain);
    s += ",\"target_isolation_domain\":";
    append_json_string(s, p.target_isolation_domain);
    s += ",\"source_model_id\":";
    append_json_string(s, p.source_model_id);
    s += ",\"target_model_id\":";
    append_json_string(s, p.target_model_id);
    s += ",\"model_params_sha\":";
    append_json_string(s, p.model_params_sha);
    s += ",\"input_sha\":";
    append_json_string(s, p.input_sha);
    s += ",\"output_sha\":";
    append_json_string(s, p.output_sha);
    s.push_back('}');
    return s;
}

void finalize_provenance_sha(KvProvenance & p) {
    const std::string pre = provenance_preimage_json(p);
    p.receipt_sha = sha256_bytes_hex(pre.data(), pre.size());
}

// -----------------------------------------------------------------------------
// Wire serialization helpers
// -----------------------------------------------------------------------------

struct ByteWriter {
    std::vector<uint8_t> & out;
    explicit ByteWriter(std::vector<uint8_t> & o) : out(o) {}

    void u32(uint32_t v) {
        out.push_back(static_cast<uint8_t>(v & 0xffu));
        out.push_back(static_cast<uint8_t>((v >> 8u) & 0xffu));
        out.push_back(static_cast<uint8_t>((v >> 16u) & 0xffu));
        out.push_back(static_cast<uint8_t>((v >> 24u) & 0xffu));
    }
    void u64(uint64_t v) {
        for (uint32_t i = 0; i < 8u; ++i) {
            out.push_back(static_cast<uint8_t>((v >> (8u * i)) & 0xffu));
        }
    }
    void f64(double v) {
        uint64_t bits = 0;
        std::memcpy(&bits, &v, sizeof(bits));
        u64(bits);
    }
    void str(const std::string & s) {
        u32(static_cast<uint32_t>(s.size()));
        out.insert(out.end(), s.begin(), s.end());
    }
    void vec_d(const std::vector<double> & v) {
        u32(static_cast<uint32_t>(v.size()));
        for (double x : v) {
            f64(x);
        }
    }
};

struct ByteReader {
    const uint8_t * p;
    size_t len;
    size_t pos;
    bool ok;

    ByteReader(const uint8_t * data, size_t size)
        : p(data), len(size), pos(0), ok(true) {}

    void require(size_t n) {
        if (!ok || n > len - pos) {
            ok = false;
        }
    }
    uint32_t u32() {
        require(4u);
        if (!ok) {
            return 0u;
        }
        const uint32_t v = static_cast<uint32_t>(p[pos]) |
                           (static_cast<uint32_t>(p[pos + 1u]) << 8u) |
                           (static_cast<uint32_t>(p[pos + 2u]) << 16u) |
                           (static_cast<uint32_t>(p[pos + 3u]) << 24u);
        pos += 4u;
        return v;
    }
    uint64_t u64() {
        require(8u);
        if (!ok) {
            return 0u;
        }
        uint64_t v = 0;
        for (uint32_t i = 0; i < 8u; ++i) {
            v |= static_cast<uint64_t>(p[pos + i]) << (8u * i);
        }
        pos += 8u;
        return v;
    }
    double f64() {
        const uint64_t bits = u64();
        double v = 0.0;
        std::memcpy(&v, &bits, sizeof(v));
        return v;
    }
    std::string str() {
        const uint32_t n = u32();
        if (!ok || n > 4096u) {
            ok = false;
            return std::string();
        }
        require(n);
        if (!ok) {
            return std::string();
        }
        std::string s(reinterpret_cast<const char *>(p + pos), n);
        pos += n;
        return s;
    }
    bool vec_d(std::vector<double> & out, uint32_t max_count) {
        const uint32_t n = u32();
        if (!ok || n > max_count) {
            ok = false;
            return false;
        }
        require(static_cast<size_t>(n) * 8u);
        if (!ok) {
            return false;
        }
        out.assign(n, 0.0);
        for (uint32_t i = 0; i < n; ++i) {
            out[i] = f64();
        }
        return ok;
    }
};

void write_geometry(ByteWriter & w, const KvGeometry & g) {
    w.u32(g.n_layers);
    w.u32(g.n_heads);
    w.u32(g.head_dim);
    w.f64(g.rotary_base);
    w.u32(g.rotary_dim);
    w.u32(g.gqa_group);
}

bool read_geometry(ByteReader & r, KvGeometry & g) {
    g.n_layers = r.u32();
    g.n_heads = r.u32();
    g.head_dim = r.u32();
    g.rotary_base = r.f64();
    g.rotary_dim = r.u32();
    g.gqa_group = r.u32();
    return r.ok;
}

void write_config(ByteWriter & w, const KvAdapterConfig & c) {
    w.u32(static_cast<uint32_t>(c.method));
    w.f64(c.ridge_lambda);
    w.u32(c.max_rank);
    w.u32(c.min_pairs);
    w.f64(c.rank_tolerance);
    w.f64(c.min_retained_energy);
    w.f64(c.ood_sigma);
    w.f64(c.min_scale_ratio);
    w.f64(c.max_scale_ratio);
    w.u32(c.max_jacobi_sweeps);
    w.u32(c.rotary_align ? 1u : 0u);
}

bool read_config(ByteReader & r, KvAdapterConfig & c) {
    const uint32_t m = r.u32();
    if (m > 2u) {
        return false;
    }
    c.method = static_cast<KvAdapterMethod>(m);
    c.ridge_lambda = r.f64();
    c.max_rank = r.u32();
    c.min_pairs = r.u32();
    c.rank_tolerance = r.f64();
    c.min_retained_energy = r.f64();
    c.ood_sigma = r.f64();
    c.min_scale_ratio = r.f64();
    c.max_scale_ratio = r.f64();
    c.max_jacobi_sweeps = r.u32();
    const uint32_t ra = r.u32();
    if (ra > 1u) {
        return false;
    }
    c.rotary_align = (ra != 0u);
    return r.ok;
}

void write_channel(ByteWriter & w, const KvChannelAdapter & c) {
    w.u32(static_cast<uint32_t>(static_cast<int32_t>(c.fit_status)));
    w.u32(c.calibrated ? 1u : 0u);
    w.u32(c.src_width);
    w.u32(c.tgt_width);
    w.u32(c.rank);
    w.u32(c.pairs);
    w.f64(c.ridge_lambda);
    w.f64(c.residual_rel_rms);
    w.f64(c.residual_rel_std);
    w.f64(c.alignment_energy);
    w.f64(c.scale_ratio);
    w.f64(c.output_rms);
    w.f64(c.train_maha_mean);
    w.f64(c.train_maha_std);
    w.f64(c.ood_maha_threshold);
    w.vec_d(c.src_mean);
    w.vec_d(c.tgt_mean);
    w.vec_d(c.src_var);
    w.vec_d(c.map);
    w.vec_d(c.singular_values);
    w.str(c.dataset_sha);
    w.str(c.params_sha);
}

bool read_channel(ByteReader & r, KvChannelAdapter & c) {
    const uint32_t fs = r.u32();
    c.fit_status = static_cast<KvBridgeStatus>(static_cast<int32_t>(fs));
    const uint32_t cal = r.u32();
    if (cal > 1u) {
        return false;
    }
    c.calibrated = (cal != 0u);
    c.src_width = r.u32();
    c.tgt_width = r.u32();
    c.rank = r.u32();
    c.pairs = r.u32();
    if (!r.ok || c.src_width == 0u || c.tgt_width == 0u ||
        c.src_width > kKvBridgeMaxWidth ||
        c.tgt_width > kKvBridgeMaxWidth ||
        c.pairs > kKvBridgeMaxPairs ||
        c.rank > kKvBridgeMaxWidth) {
        return false;
    }
    c.ridge_lambda = r.f64();
    c.residual_rel_rms = r.f64();
    c.residual_rel_std = r.f64();
    c.alignment_energy = r.f64();
    c.scale_ratio = r.f64();
    c.output_rms = r.f64();
    c.train_maha_mean = r.f64();
    c.train_maha_std = r.f64();
    c.ood_maha_threshold = r.f64();
    if (!r.vec_d(c.src_mean, kKvBridgeMaxWidth) ||
        !r.vec_d(c.tgt_mean, kKvBridgeMaxWidth) ||
        !r.vec_d(c.src_var, kKvBridgeMaxWidth) ||
        !r.vec_d(c.map, static_cast<uint32_t>(kKvBridgeMaxMapElements)) ||
        !r.vec_d(c.singular_values, kKvBridgeMaxWidth)) {
        return false;
    }
    c.dataset_sha = r.str();
    c.params_sha = r.str();
    return r.ok;
}

} // namespace

// -----------------------------------------------------------------------------
// Public status / geometry helpers
// -----------------------------------------------------------------------------

const char * kv_bridge_status_reason(KvBridgeStatus status) {
    switch (status) {
        case KvBridgeStatus::Ok:
            return "OK";
        case KvBridgeStatus::InvalidArgument:
            return "NODATA:kv-bridge-invalid-argument";
        case KvBridgeStatus::NonFiniteInput:
            return "RED:kv-bridge-non-finite";
        case KvBridgeStatus::EmptyInput:
            return "NODATA:kv-bridge-empty-input";
        case KvBridgeStatus::Degenerate:
            return "NODATA:kv-bridge-degenerate";
        case KvBridgeStatus::DimensionTooLarge:
            return "NODATA:kv-bridge-dimension-too-large";
        case KvBridgeStatus::InsufficientPairs:
            return "NODATA:kv-bridge-insufficient-pairs";
        case KvBridgeStatus::NotCalibrated:
            return "NODATA:kv-bridge-not-calibrated";
        case KvBridgeStatus::LowConfidence:
            return "RED:kv-bridge-low-confidence";
        case KvBridgeStatus::OutOfDistribution:
            return "RED:kv-bridge-out-of-distribution";
        case KvBridgeStatus::TamperDetected:
            return "RED:kv-bridge-tamper";
        case KvBridgeStatus::RightsDenied:
            return "RED:kv-bridge-rights-denied";
        case KvBridgeStatus::AuthorityDenied:
            return "RED:kv-bridge-authority-denied";
        case KvBridgeStatus::IsolationDenied:
            return "RED:kv-bridge-isolation-denied";
        case KvBridgeStatus::SessionDenied:
            return "RED:kv-bridge-session-denied";
        case KvBridgeStatus::ShapeMismatch:
            return "RED:kv-bridge-shape-mismatch";
        case KvBridgeStatus::RankInvalid:
            return "RED:kv-bridge-rank-invalid";
        case KvBridgeStatus::ScaleInvalid:
            return "RED:kv-bridge-scale-invalid";
        case KvBridgeStatus::SerializationError:
            return "NODATA:kv-bridge-serialization-error";
        case KvBridgeStatus::Truncated:
            return "RED:kv-bridge-truncated";
        case KvBridgeStatus::ForkDenied:
            return "RED:kv-bridge-fork-denied";
    }
    return "NODATA:kv-bridge-unknown-status";
}

const char * kv_bridge_execution_class() {
    return "classical-cpu";
}

const char * kv_adapter_method_name(KvAdapterMethod method) {
    switch (method) {
        case KvAdapterMethod::Ridge:
            return "ridge";
        case KvAdapterMethod::LowRankProcrustes:
            return "low-rank-procrustes";
        case KvAdapterMethod::Linear:
            return "linear";
    }
    return "unknown";
}

uint32_t kv_geometry_width(const KvGeometry & geometry) {
    const uint64_t w = static_cast<uint64_t>(geometry.n_heads) *
                       static_cast<uint64_t>(geometry.head_dim);
    if (w > 0xffffffffull) {
        return 0u;
    }
    return static_cast<uint32_t>(w);
}

uint32_t kv_geometry_rotary_dim(const KvGeometry & geometry) {
    return (geometry.rotary_dim == 0u) ? geometry.head_dim
                                       : geometry.rotary_dim;
}

const char * kv_transfer_mode_name(KvTransferMode mode) {
    switch (mode) {
        case KvTransferMode::Translate:
            return "translate";
        case KvTransferMode::Graft:
            return "graft";
        case KvTransferMode::Fork:
            return "fork";
    }
    return "unknown";
}

const char * kv_fallback_action_name(KvFallbackAction action) {
    switch (action) {
        case KvFallbackAction::None:
            return "none";
        case KvFallbackAction::RecomputeTargetKv:
            return "recompute-target-kv";
        case KvFallbackAction::TranslateText:
            return "translate-text";
    }
    return "unknown";
}

void kv_apply_rotary(
        float * vec,
        uint32_t n_heads,
        uint32_t head_dim,
        uint32_t rotary_dim,
        double rotary_base,
        uint32_t position,
        bool inverse) {
    if (vec == nullptr || n_heads == 0u || head_dim == 0u ||
        rotary_dim > head_dim || !std::isfinite(rotary_base) ||
        rotary_base <= 0.0) {
        return;
    }
    const uint32_t eff = (rotary_dim == 0u) ? head_dim : rotary_dim;
    const uint32_t pairs = eff / 2u;
    if (pairs == 0u || position == 0u) {
        return;
    }
    for (uint32_t h = 0; h < n_heads; ++h) {
        for (uint32_t i = 0; i < pairs; ++i) {
            const double exponent =
                    -2.0 * static_cast<double>(i) / static_cast<double>(eff);
            const double freq = std::pow(rotary_base, exponent);
            double angle = static_cast<double>(position) * freq;
            if (inverse) {
                angle = -angle;
            }
            const double c = std::cos(angle);
            const double s = std::sin(angle);
            const size_t idx = static_cast<size_t>(h) * head_dim + 2u * i;
            const double x0 = vec[idx];
            const double x1 = vec[idx + 1u];
            vec[idx] = static_cast<float>(x0 * c - x1 * s);
            vec[idx + 1u] = static_cast<float>(x0 * s + x1 * c);
        }
    }
}

// -----------------------------------------------------------------------------
// Fit / verify
// -----------------------------------------------------------------------------

KvBridgeStatus fit_kv_bridge(
        const KvBridgeSpec & spec,
        const KvAdapterConfig & config,
        const std::vector<KvPairedLayer> & layers,
        KvBridgeModel & out) {
    if (!validate_spec(spec) || !validate_config(config)) {
        reset_model(out, spec, config, KvBridgeStatus::InvalidArgument);
        return out.fit_status;
    }
    if (layers.empty()) {
        reset_model(out, spec, config, KvBridgeStatus::EmptyInput);
        return out.fit_status;
    }
    if (layers.size() != spec.src.n_layers) {
        reset_model(out, spec, config, KvBridgeStatus::ShapeMismatch);
        return out.fit_status;
    }
    const uint32_t src_w = kv_geometry_width(spec.src);
    const uint32_t tgt_w = kv_geometry_width(spec.tgt);

    for (const KvPairedLayer & l : layers) {
        if (l.n_pairs == 0u) {
            reset_model(out, spec, config, KvBridgeStatus::EmptyInput);
            return out.fit_status;
        }
        if (l.n_pairs < config.min_pairs) {
            reset_model(out, spec, config,
                        KvBridgeStatus::InsufficientPairs);
            return out.fit_status;
        }
        if (l.n_pairs > kKvBridgeMaxPairs) {
            reset_model(out, spec, config,
                        KvBridgeStatus::DimensionTooLarge);
            return out.fit_status;
        }
        const size_t sn = static_cast<size_t>(l.n_pairs) * src_w;
        const size_t tn = static_cast<size_t>(l.n_pairs) * tgt_w;
        if (l.src_k.size() != sn || l.src_v.size() != sn ||
            l.tgt_k.size() != tn || l.tgt_v.size() != tn) {
            reset_model(out, spec, config, KvBridgeStatus::ShapeMismatch);
            return out.fit_status;
        }
        if (!l.positions.empty() && l.positions.size() != l.n_pairs) {
            reset_model(out, spec, config, KvBridgeStatus::ShapeMismatch);
            return out.fit_status;
        }
        if (!all_finite_f32(l.src_k) || !all_finite_f32(l.src_v) ||
            !all_finite_f32(l.tgt_k) || !all_finite_f32(l.tgt_v)) {
            reset_model(out, spec, config,
                        KvBridgeStatus::NonFiniteInput);
            return out.fit_status;
        }
    }

    KvBridgeModel model;
    model.spec = spec;
    model.config = config;
    model.rotary_aligned = config.rotary_align;
    model.layers.resize(layers.size());

    for (size_t li = 0; li < layers.size(); ++li) {
        const KvPairedLayer & l = layers[li];
        KvBridgeStatus st = fit_channel(
                l.src_k, l.tgt_k, l.n_pairs, src_w, tgt_w, spec, config,
                true, l.positions, model.layers[li].k);
        if (st != KvBridgeStatus::Ok) {
            reset_model(out, spec, config, st);
            return out.fit_status;
        }
        st = fit_channel(
                l.src_v, l.tgt_v, l.n_pairs, src_w, tgt_w, spec, config,
                false, l.positions, model.layers[li].v);
        if (st != KvBridgeStatus::Ok) {
            reset_model(out, spec, config, st);
            return out.fit_status;
        }
    }

    Sha256Ctx dctx;
    for (size_t li = 0; li < model.layers.size(); ++li) {
        const std::string & ks = model.layers[li].k.dataset_sha;
        const std::string & vs = model.layers[li].v.dataset_sha;
        dctx.update(reinterpret_cast<const uint8_t *>(ks.data()), ks.size());
        dctx.update(reinterpret_cast<const uint8_t *>(vs.data()), vs.size());
    }
    model.dataset_sha = sha256_ctx_hex(dctx);
    model.fit_status = KvBridgeStatus::Ok;
    model.calibrated = true;
    const std::string params_json = model_params_canonical_json_impl(model);
    model.params_sha = sha256_bytes_hex(params_json.data(), params_json.size());
    out = std::move(model);
    return KvBridgeStatus::Ok;
}

KvBridgeStatus verify_kv_bridge_model(const KvBridgeModel & model) {
    if (!validate_spec(model.spec) || !validate_config(model.config)) {
        return KvBridgeStatus::InvalidArgument;
    }
    if (!model.calibrated || model.fit_status != KvBridgeStatus::Ok) {
        return KvBridgeStatus::NotCalibrated;
    }
    if (model.rotary_aligned != model.config.rotary_align) {
        return KvBridgeStatus::TamperDetected;
    }
    if (model.layers.size() != model.spec.src.n_layers) {
        return KvBridgeStatus::ShapeMismatch;
    }
    const uint32_t src_w = kv_geometry_width(model.spec.src);
    const uint32_t tgt_w = kv_geometry_width(model.spec.tgt);
    for (const KvLayerAdapter & la : model.layers) {
        KvBridgeStatus st = verify_channel(la.k, src_w, tgt_w, model.config);
        if (st != KvBridgeStatus::Ok) {
            return st;
        }
        st = verify_channel(la.v, src_w, tgt_w, model.config);
        if (st != KvBridgeStatus::Ok) {
            return st;
        }
    }
    if (!is_hex64(model.dataset_sha)) {
        return KvBridgeStatus::TamperDetected;
    }
    const std::string params_json = model_params_canonical_json_impl(model);
    const std::string expect =
            sha256_bytes_hex(params_json.data(), params_json.size());
    if (model.params_sha != expect) {
        return KvBridgeStatus::TamperDetected;
    }
    return KvBridgeStatus::Ok;
}

// -----------------------------------------------------------------------------
// Confidence / mapping
// -----------------------------------------------------------------------------

KvBridgeStatus estimate_kv_confidence(
        const KvBridgeModel & model,
        uint32_t layer,
        KvChannel channel,
        const float * src,
        uint32_t src_width,
        uint32_t position,
        KvTransferConfidence & out) {
    out = KvTransferConfidence();
    const KvBridgeStatus mv = verify_kv_bridge_model(model);
    if (mv != KvBridgeStatus::Ok) {
        out.status = mv;
        return mv;
    }
    if (layer >= model.layers.size() || src == nullptr) {
        out.status = KvBridgeStatus::InvalidArgument;
        return out.status;
    }
    const uint32_t expect_w = kv_geometry_width(model.spec.src);
    if (src_width != expect_w) {
        out.status = KvBridgeStatus::ShapeMismatch;
        return out.status;
    }
    const KvChannelAdapter & a = (channel == KvChannel::Key)
                                         ? model.layers[layer].k
                                         : model.layers[layer].v;
    std::vector<double> x;
    if (!convert_source(src, src_width, x)) {
        out.status = KvBridgeStatus::NonFiniteInput;
        return out.status;
    }
    apply_prepared_rotary_source(model, channel == KvChannel::Key,
                                 position, x);
    compute_confidence(a, x, out);
    return KvBridgeStatus::Ok;
}

KvBridgeStatus map_kv_vector(
        const KvBridgeModel & model,
        uint32_t layer,
        KvChannel channel,
        const float * src,
        uint32_t src_width,
        uint32_t position,
        std::vector<float> & out,
        KvTransferConfidence * confidence) {
    out.clear();
    if (confidence != nullptr) {
        *confidence = KvTransferConfidence();
    }
    const KvBridgeStatus mv = verify_kv_bridge_model(model);
    if (mv != KvBridgeStatus::Ok) {
        if (confidence != nullptr) {
            confidence->status = mv;
        }
        return mv;
    }
    if (layer >= model.layers.size() || src == nullptr) {
        if (confidence != nullptr) {
            confidence->status = KvBridgeStatus::InvalidArgument;
        }
        return KvBridgeStatus::InvalidArgument;
    }
    const uint32_t src_w = kv_geometry_width(model.spec.src);
    const uint32_t tgt_w = kv_geometry_width(model.spec.tgt);
    if (src_width != src_w) {
        if (confidence != nullptr) {
            confidence->status = KvBridgeStatus::ShapeMismatch;
        }
        return KvBridgeStatus::ShapeMismatch;
    }
    const bool is_key = (channel == KvChannel::Key);
    const KvChannelAdapter & a = is_key ? model.layers[layer].k
                                        : model.layers[layer].v;
    std::vector<double> x;
    if (!convert_source(src, src_width, x)) {
        if (confidence != nullptr) {
            confidence->status = KvBridgeStatus::NonFiniteInput;
        }
        return KvBridgeStatus::NonFiniteInput;
    }
    apply_prepared_rotary_source(model, is_key, position, x);
    KvTransferConfidence conf;
    compute_confidence(a, x, conf);
    std::vector<double> y;
    map_prepared_centered(a, x, y);
    apply_prepared_rotary_target(model, is_key, position, y);
    out.resize(tgt_w);
    for (uint32_t i = 0; i < tgt_w; ++i) {
        if (!std::isfinite(y[i])) {
            out.clear();
            if (confidence != nullptr) {
                confidence->status = KvBridgeStatus::NonFiniteInput;
            }
            return KvBridgeStatus::NonFiniteInput;
        }
        out[i] = static_cast<float>(y[i]);
    }
    if (confidence != nullptr) {
        *confidence = conf;
    }
    return KvBridgeStatus::Ok;
}

// -----------------------------------------------------------------------------
// Gated transfer
// -----------------------------------------------------------------------------

KvBridgeStatus transfer_kv_block(
        const KvBridgeModel & model,
        const KvTransferRequest & req,
        KvTransferResult & out) {
    out = KvTransferResult();
    out.layer = req.layer;
    out.n_tokens = req.n_tokens;
    out.tgt_width = kv_geometry_width(model.spec.tgt);
    out.provenance.mode = req.mode;
    out.provenance.layer = req.layer;
    out.provenance.n_tokens = req.n_tokens;
    out.provenance.grafted = (req.mode == KvTransferMode::Graft);
    out.provenance.forked = (req.mode == KvTransferMode::Fork);
    out.provenance.source_session = req.source.session_id;
    out.provenance.target_session = req.target.session_id;
    out.provenance.source_isolation_domain = req.source.isolation_domain;
    out.provenance.target_isolation_domain = req.target.isolation_domain;
    out.provenance.source_model_id = req.source.model_id;
    out.provenance.target_model_id = req.target.model_id;
    out.provenance.position_start =
            req.positions.empty() ? 0u : req.positions[0];

    auto fail = [&out](KvBridgeStatus st, KvFallbackAction fb) {
        out.status = st;
        out.reason = kv_bridge_status_reason(st);
        out.applied = false;
        out.fallback = fb;
        out.mapped_k.clear();
        out.mapped_v.clear();
        out.provenance.fallback = (fb != KvFallbackAction::None);
        out.provenance.fallback_action = fb;
        return st;
    };

    const KvBridgeStatus mv = verify_kv_bridge_model(model);
    if (mv != KvBridgeStatus::Ok) {
        return fail(mv, KvFallbackAction::None);
    }
    out.provenance.model_params_sha = model.params_sha;
    const uint32_t src_w = kv_geometry_width(model.spec.src);
    const uint32_t tgt_w = kv_geometry_width(model.spec.tgt);
    out.tgt_width = tgt_w;

    // Rights gate.
    if (!req.rights.read_source_kv || !req.rights.write_target_kv) {
        return fail(KvBridgeStatus::RightsDenied, KvFallbackAction::None);
    }
    if (req.mode == KvTransferMode::Graft && !req.rights.graft_target) {
        return fail(KvBridgeStatus::RightsDenied, KvFallbackAction::None);
    }
    if (req.mode == KvTransferMode::Fork && !req.rights.fork_session) {
        return fail(KvBridgeStatus::ForkDenied, KvFallbackAction::None);
    }

    // Isolation gate (default-deny quarantine and cross-domain transfer).
    if (req.source.quarantined) {
        return fail(KvBridgeStatus::IsolationDenied, KvFallbackAction::None);
    }
    if (req.source.isolation_domain.empty() ||
        req.target.isolation_domain.empty()) {
        return fail(KvBridgeStatus::IsolationDenied, KvFallbackAction::None);
    }
    if (req.source.isolation_domain != req.target.isolation_domain &&
        !req.policy.allow_cross_isolation) {
        return fail(KvBridgeStatus::IsolationDenied, KvFallbackAction::None);
    }

    // Session gate. Fork with its explicit right may branch to a new session.
    if (req.source.session_id.empty() || req.target.session_id.empty()) {
        return fail(KvBridgeStatus::SessionDenied, KvFallbackAction::None);
    }
    if (req.source.session_id != req.target.session_id &&
        !req.policy.allow_cross_session &&
        !(req.mode == KvTransferMode::Fork && req.rights.fork_session)) {
        return fail(KvBridgeStatus::SessionDenied, KvFallbackAction::None);
    }

    // Authority / signed-command gate.
    if (req.authority.level < req.policy.min_authority) {
        return fail(KvBridgeStatus::AuthorityDenied, KvFallbackAction::None);
    }
    if (req.policy.require_signed_command && !req.authority.signed_command) {
        return fail(KvBridgeStatus::AuthorityDenied, KvFallbackAction::None);
    }

    // Request shape / finiteness.
    if (req.layer >= model.layers.size()) {
        return fail(KvBridgeStatus::InvalidArgument, KvFallbackAction::None);
    }
    if (req.n_tokens == 0u) {
        return fail(KvBridgeStatus::EmptyInput, KvFallbackAction::None);
    }
    if (req.n_tokens > kKvBridgeMaxPairs) {
        return fail(KvBridgeStatus::DimensionTooLarge,
                    KvFallbackAction::None);
    }
    const size_t expect_n = static_cast<size_t>(req.n_tokens) * src_w;
    if (req.src_k.size() != expect_n || req.src_v.size() != expect_n) {
        return fail(KvBridgeStatus::ShapeMismatch, KvFallbackAction::None);
    }
    if (!req.positions.empty() && req.positions.size() != req.n_tokens) {
        return fail(KvBridgeStatus::ShapeMismatch, KvFallbackAction::None);
    }
    if (!all_finite_f32(req.src_k) || !all_finite_f32(req.src_v)) {
        return fail(KvBridgeStatus::NonFiniteInput, KvFallbackAction::None);
    }
    if (!std::isfinite(req.policy.min_confidence) ||
        req.policy.min_confidence < 0.0 ||
        req.policy.min_confidence > 1.0) {
        return fail(KvBridgeStatus::InvalidArgument, KvFallbackAction::None);
    }

    const bool is_key = true;
    const KvLayerAdapter & la = model.layers[req.layer];
    out.mapped_k.assign(static_cast<size_t>(req.n_tokens) * tgt_w, 0.0f);
    out.mapped_v.assign(static_cast<size_t>(req.n_tokens) * tgt_w, 0.0f);
    out.token_confidence.assign(req.n_tokens, 0.0);
    double conf_sum = 0.0;
    double min_conf = 1.0;
    std::vector<double> xk(src_w, 0.0);
    std::vector<double> xv(src_w, 0.0);
    std::vector<double> yk(tgt_w, 0.0);
    std::vector<double> yv(tgt_w, 0.0);
    for (uint32_t t = 0; t < req.n_tokens; ++t) {
        const uint32_t pos = req.positions.empty() ? t : req.positions[t];
        const size_t soff = static_cast<size_t>(t) * src_w;
        for (uint32_t i = 0; i < src_w; ++i) {
            xk[i] = static_cast<double>(req.src_k[soff + i]);
            xv[i] = static_cast<double>(req.src_v[soff + i]);
        }
        apply_prepared_rotary_source(model, is_key, pos, xk);
        KvTransferConfidence ck;
        KvTransferConfidence cv;
        compute_confidence(la.k, xk, ck);
        compute_confidence(la.v, xv, cv);
        const double tc = std::min(ck.confidence, cv.confidence);
        const bool in_dist =
                ck.in_distribution && cv.in_distribution;
        out.token_confidence[t] = tc;
        if (!in_dist && !req.policy.allow_out_of_distribution) {
            out.rejected_tokens = 1u;
            out.in_distribution_tokens = t;
            return fail(KvBridgeStatus::OutOfDistribution,
                        req.policy.fallback_on_reject);
        }
        if (tc < req.policy.min_confidence) {
            out.rejected_tokens = 1u;
            out.in_distribution_tokens = t;
            return fail(KvBridgeStatus::LowConfidence,
                        req.policy.fallback_on_reject);
        }
        map_prepared_centered(la.k, xk, yk);
        apply_prepared_rotary_target(model, is_key, pos, yk);
        map_prepared_centered(la.v, xv, yv);
        const size_t toff = static_cast<size_t>(t) * tgt_w;
        for (uint32_t i = 0; i < tgt_w; ++i) {
            if (!std::isfinite(yk[i]) || !std::isfinite(yv[i])) {
                out.rejected_tokens = 1u;
                return fail(KvBridgeStatus::NonFiniteInput,
                            KvFallbackAction::None);
            }
            out.mapped_k[toff + i] = static_cast<float>(yk[i]);
            out.mapped_v[toff + i] = static_cast<float>(yv[i]);
        }
        if (in_dist) {
            ++out.in_distribution_tokens;
        }
        conf_sum += tc;
        if (tc < min_conf) {
            min_conf = tc;
        }
    }
    out.min_confidence = min_conf;
    out.mean_confidence = conf_sum / static_cast<double>(req.n_tokens);
    out.provenance.input_sha = hash_input_request(req, src_w);
    out.provenance.output_sha = hash_output_buffers(
            out.mapped_k, out.mapped_v, tgt_w);
    finalize_provenance_sha(out.provenance);
    out.status = KvBridgeStatus::Ok;
    out.applied = true;
    out.fallback = KvFallbackAction::None;
    out.reason = kv_bridge_status_reason(KvBridgeStatus::Ok);
    out.rejected_tokens = 0u;
    return KvBridgeStatus::Ok;
}

// -----------------------------------------------------------------------------
// Matched controls
// -----------------------------------------------------------------------------

KvBridgeStatus evaluate_kv_bridge_controls(
        const KvBridgeModel & model,
        uint32_t layer,
        const KvPairedLayer & heldout,
        KvControlMetrics & out) {
    out = KvControlMetrics();
    const KvBridgeStatus mv = verify_kv_bridge_model(model);
    if (mv != KvBridgeStatus::Ok) {
        out.status = mv;
        return mv;
    }
    if (layer >= model.layers.size() || heldout.n_pairs == 0u) {
        out.status = KvBridgeStatus::InvalidArgument;
        return out.status;
    }
    const uint32_t src_w = kv_geometry_width(model.spec.src);
    const uint32_t tgt_w = kv_geometry_width(model.spec.tgt);
    const size_t sn = static_cast<size_t>(heldout.n_pairs) * src_w;
    const size_t tn = static_cast<size_t>(heldout.n_pairs) * tgt_w;
    if (heldout.src_k.size() != sn || heldout.src_v.size() != sn ||
        heldout.tgt_k.size() != tn || heldout.tgt_v.size() != tn) {
        out.status = KvBridgeStatus::ShapeMismatch;
        return out.status;
    }
    if (!heldout.positions.empty() &&
        heldout.positions.size() != heldout.n_pairs) {
        out.status = KvBridgeStatus::ShapeMismatch;
        return out.status;
    }
    if (!all_finite_f32(heldout.src_k) || !all_finite_f32(heldout.src_v) ||
        !all_finite_f32(heldout.tgt_k) || !all_finite_f32(heldout.tgt_v)) {
        out.status = KvBridgeStatus::NonFiniteInput;
        return out.status;
    }

    const KvLayerAdapter & la = model.layers[layer];
    std::vector<double> rand_k = build_matched_random_map(
            la.k, 0x9e3779b97f4a7c15ULL ^
                          (static_cast<uint64_t>(layer) << 32u) ^ 0x1111u);
    std::vector<double> rand_v = build_matched_random_map(
            la.v, 0xd1b54a32d192ed03ULL ^
                          (static_cast<uint64_t>(layer) << 32u) ^ 0x2222u);

    const uint32_t n = heldout.n_pairs;
    const uint32_t W = tgt_w;
    std::vector<double> bridge_k(static_cast<size_t>(n) * W, 0.0);
    std::vector<double> bridge_v(static_cast<size_t>(n) * W, 0.0);
    std::vector<double> no_k(static_cast<size_t>(n) * W, 0.0);
    std::vector<double> no_v(static_cast<size_t>(n) * W, 0.0);
    std::vector<double> rnd_k(static_cast<size_t>(n) * W, 0.0);
    std::vector<double> rnd_v(static_cast<size_t>(n) * W, 0.0);
    std::vector<double> truth_k(static_cast<size_t>(n) * W, 0.0);
    std::vector<double> truth_v(static_cast<size_t>(n) * W, 0.0);

    double err_bk = 0.0, den_k = 0.0;
    double err_bv = 0.0, den_v = 0.0;
    double err_nk = 0.0, err_nv = 0.0;
    double err_rk = 0.0, err_rv = 0.0;

    for (uint32_t p = 0; p < n; ++p) {
        const uint32_t pos = heldout.positions.empty() ? p
                                                       : heldout.positions[p];
        const size_t si = static_cast<size_t>(p) * src_w;
        const size_t ti = static_cast<size_t>(p) * W;
        std::vector<double> xk(src_w), xv(src_w);
        for (uint32_t i = 0; i < src_w; ++i) {
            xk[i] = static_cast<double>(heldout.src_k[si + i]);
            xv[i] = static_cast<double>(heldout.src_v[si + i]);
        }
        for (uint32_t i = 0; i < W; ++i) {
            truth_k[ti + i] = static_cast<double>(heldout.tgt_k[ti + i]);
            truth_v[ti + i] = static_cast<double>(heldout.tgt_v[ti + i]);
        }
        std::vector<double> prepared_k = xk;
        apply_prepared_rotary_source(model, true, pos, prepared_k);
        std::vector<double> bk, bv, nk, nv, rk, rv;
        map_prepared_centered(la.k, prepared_k, bk);
        apply_prepared_rotary_target(model, true, pos, bk);
        map_prepared_centered(la.v, xv, bv);
        no_transfer_map(la.k, xk, nk);
        no_transfer_map(la.v, xv, nv);
        map_with_matrix(la.k, rand_k, prepared_k, rk);
        apply_prepared_rotary_target(model, true, pos, rk);
        map_with_matrix(la.v, rand_v, xv, rv);
        for (uint32_t i = 0; i < W; ++i) {
            bridge_k[ti + i] = bk[i];
            bridge_v[ti + i] = bv[i];
            no_k[ti + i] = nk[i];
            no_v[ti + i] = nv[i];
            rnd_k[ti + i] = rk[i];
            rnd_v[ti + i] = rv[i];
            const double dk = truth_k[ti + i];
            const double dv = truth_v[ti + i];
            den_k += dk * dk;
            den_v += dv * dv;
            err_bk += (bk[i] - dk) * (bk[i] - dk);
            err_bv += (bv[i] - dv) * (bv[i] - dv);
            err_nk += (nk[i] - dk) * (nk[i] - dk);
            err_nv += (nv[i] - dv) * (nv[i] - dv);
            err_rk += (rk[i] - dk) * (rk[i] - dk);
            err_rv += (rv[i] - dv) * (rv[i] - dv);
        }
    }
    if (!(den_k > kTiny) || !(den_v > kTiny)) {
        out.status = KvBridgeStatus::Degenerate;
        return out.status;
    }
    out.n_samples = n;
    out.bridge_k_rel_error = std::sqrt(err_bk / den_k);
    out.bridge_v_rel_error = std::sqrt(err_bv / den_v);
    out.bridge_rel_error = std::sqrt((err_bk + err_bv) / (den_k + den_v));
    out.no_transfer_k_rel_error = std::sqrt(err_nk / den_k);
    out.no_transfer_v_rel_error = std::sqrt(err_nv / den_v);
    out.no_transfer_rel_error =
            std::sqrt((err_nk + err_nv) / (den_k + den_v));
    out.random_control_k_rel_error = std::sqrt(err_rk / den_k);
    out.random_control_v_rel_error = std::sqrt(err_rv / den_v);
    out.random_control_rel_error =
            std::sqrt((err_rk + err_rv) / (den_k + den_v));
    out.recompute_oracle_rel_error = 0.0;

    bool ok_b = false, ok_n = false, ok_r = false;
    out.bridge_attention_error = attention_proxy_error(
            truth_k, truth_v, bridge_k, bridge_v, n, model.spec.tgt, ok_b);
    out.no_transfer_attention_error = attention_proxy_error(
            truth_k, truth_v, no_k, no_v, n, model.spec.tgt, ok_n);
    out.random_attention_error = attention_proxy_error(
            truth_k, truth_v, rnd_k, rnd_v, n, model.spec.tgt, ok_r);
    out.recompute_oracle_attention_error = 0.0;
    if (!ok_b || !ok_n || !ok_r) {
        out.status = KvBridgeStatus::Degenerate;
        return out.status;
    }
    out.status = KvBridgeStatus::Ok;
    return KvBridgeStatus::Ok;
}

// -----------------------------------------------------------------------------
// Canonical JSON / receipts / wire
// -----------------------------------------------------------------------------

std::string kv_bridge_sha256_hex(const void * data, size_t len) {
    return sha256_bytes_hex(data, len);
}

std::string kv_bridge_params_canonical_json(const KvBridgeModel & model) {
    return model_params_canonical_json_impl(model);
}

std::string kv_bridge_params_sha256(const KvBridgeModel & model) {
    const std::string json = model_params_canonical_json_impl(model);
    return sha256_bytes_hex(json.data(), json.size());
}

KvBridgeStatus emit_kv_bridge_receipt(
        const KvTransferResult & result,
        KvBridgeReceipt & out) {
    out = KvBridgeReceipt();
    out.status = result.status;
    out.applied = result.applied;
    out.fallback = result.fallback;
    out.status_reason = result.reason.empty()
                                ? kv_bridge_status_reason(result.status)
                                : result.reason;
    out.layer = result.layer;
    out.n_tokens = result.n_tokens;
    out.in_distribution_tokens = result.in_distribution_tokens;
    out.rejected_tokens = result.rejected_tokens;
    out.min_confidence = result.min_confidence;
    out.mean_confidence = result.mean_confidence;
    out.grafted = result.provenance.grafted;
    out.forked = result.provenance.forked;
    out.source_session = result.provenance.source_session;
    out.target_session = result.provenance.target_session;
    out.source_model_id = result.provenance.source_model_id;
    out.target_model_id = result.provenance.target_model_id;
    out.model_params_sha = result.provenance.model_params_sha;
    out.input_sha = result.provenance.input_sha;
    out.output_sha = result.provenance.output_sha;
    const std::string pre = kv_bridge_receipt_preimage_json(out);
    out.receipt_sha = sha256_bytes_hex(pre.data(), pre.size());
    return out.status;
}

std::string kv_bridge_receipt_preimage_json(const KvBridgeReceipt & r) {
    std::string s = "{\"status\":";
    s += std::to_string(static_cast<int32_t>(r.status));
    s += ",\"status_reason\":";
    append_json_string(s, r.status_reason);
    s += ",\"applied\":";
    append_bool(s, r.applied);
    s += ",\"fallback\":";
    s += std::to_string(static_cast<uint32_t>(r.fallback));
    s += ",\"layer\":";
    s += std::to_string(r.layer);
    s += ",\"n_tokens\":";
    s += std::to_string(r.n_tokens);
    s += ",\"in_distribution_tokens\":";
    s += std::to_string(r.in_distribution_tokens);
    s += ",\"rejected_tokens\":";
    s += std::to_string(r.rejected_tokens);
    s += ",\"min_confidence\":";
    append_double(s, r.min_confidence);
    s += ",\"mean_confidence\":";
    append_double(s, r.mean_confidence);
    s += ",\"grafted\":";
    append_bool(s, r.grafted);
    s += ",\"forked\":";
    append_bool(s, r.forked);
    s += ",\"source_session\":";
    append_json_string(s, r.source_session);
    s += ",\"target_session\":";
    append_json_string(s, r.target_session);
    s += ",\"source_model_id\":";
    append_json_string(s, r.source_model_id);
    s += ",\"target_model_id\":";
    append_json_string(s, r.target_model_id);
    s += ",\"model_params_sha\":";
    append_json_string(s, r.model_params_sha);
    s += ",\"input_sha\":";
    append_json_string(s, r.input_sha);
    s += ",\"output_sha\":";
    append_json_string(s, r.output_sha);
    s.push_back('}');
    return s;
}

std::string kv_bridge_receipt_canonical_json(const KvBridgeReceipt & r) {
    std::string s = kv_bridge_receipt_preimage_json(r);
    s.pop_back(); // remove closing '}'
    s += ",\"receipt_sha\":";
    append_json_string(s, r.receipt_sha);
    s.push_back('}');
    return s;
}

KvBridgeStatus serialize_kv_bridge(
        const KvBridgeModel & model,
        std::vector<uint8_t> & wire) {
    wire.clear();
    const KvBridgeStatus mv = verify_kv_bridge_model(model);
    if (mv != KvBridgeStatus::Ok) {
        return mv;
    }
    std::vector<uint8_t> payload;
    payload.reserve(1024u);
    ByteWriter w(payload);
    write_geometry(w, model.spec.src);
    write_geometry(w, model.spec.tgt);
    write_config(w, model.config);
    w.u32(static_cast<uint32_t>(static_cast<int32_t>(model.fit_status)));
    w.u32(model.calibrated ? 1u : 0u);
    w.u32(model.rotary_aligned ? 1u : 0u);
    w.str(model.dataset_sha);
    w.str(model.params_sha);
    w.u32(static_cast<uint32_t>(model.layers.size()));
    for (const KvLayerAdapter & la : model.layers) {
        write_channel(w, la.k);
        write_channel(w, la.v);
    }
    if (payload.size() > 64u * 1024u * 1024u) {
        return KvBridgeStatus::DimensionTooLarge;
    }
    wire.reserve(48u + payload.size());
    const char magic[4] = {'K', 'V', 'B', '1'};
    wire.insert(wire.end(), magic, magic + 4);
    ByteWriter hw(wire);
    hw.u32(1u); // version
    hw.u64(static_cast<uint64_t>(payload.size()));
    // wire_sha256 = SHA-256(header[0..16) || payload)
    Sha256Ctx ctx;
    ctx.update(wire.data(), wire.size());
    ctx.update(payload.data(), payload.size());
    const std::string sha = sha256_ctx_hex(ctx);
    for (size_t i = 0; i < 32u; ++i) {
        const char hi = sha[i * 2u];
        const char lo = sha[i * 2u + 1u];
        auto nib = [](char c) -> uint8_t {
            if (c >= '0' && c <= '9') {
                return static_cast<uint8_t>(c - '0');
            }
            return static_cast<uint8_t>(c - 'a' + 10);
        };
        wire.push_back(static_cast<uint8_t>((nib(hi) << 4u) | nib(lo)));
    }
    wire.insert(wire.end(), payload.begin(), payload.end());
    return KvBridgeStatus::Ok;
}

KvBridgeStatus deserialize_kv_bridge(
        const uint8_t * wire,
        size_t wire_len,
        KvBridgeModel & out) {
    out = KvBridgeModel();
    if (wire == nullptr && wire_len > 0u) {
        out.fit_status = KvBridgeStatus::InvalidArgument;
        return out.fit_status;
    }
    if (wire_len < 48u) {
        out.fit_status = KvBridgeStatus::Truncated;
        return out.fit_status;
    }
    if (wire[0] != 'K' || wire[1] != 'V' || wire[2] != 'B' ||
        wire[3] != '1') {
        out.fit_status = KvBridgeStatus::SerializationError;
        return out.fit_status;
    }
    ByteReader hr(wire + 4u, 12u);
    const uint32_t version = hr.u32();
    const uint64_t payload_len = hr.u64();
    if (!hr.ok || version != 1u) {
        out.fit_status = KvBridgeStatus::SerializationError;
        return out.fit_status;
    }
    if (payload_len > 64ull * 1024ull * 1024ull) {
        out.fit_status = KvBridgeStatus::DimensionTooLarge;
        return out.fit_status;
    }
    if (wire_len < 48u + static_cast<size_t>(payload_len)) {
        out.fit_status = KvBridgeStatus::Truncated;
        return out.fit_status;
    }
    if (wire_len != 48u + static_cast<size_t>(payload_len)) {
        out.fit_status = KvBridgeStatus::SerializationError;
        return out.fit_status;
    }
    Sha256Ctx ctx;
    ctx.update(wire, 16u);
    ctx.update(wire + 48u, static_cast<size_t>(payload_len));
    uint8_t digest[32];
    ctx.final(digest);
    if (std::memcmp(digest, wire + 16u, 32u) != 0) {
        out.fit_status = KvBridgeStatus::TamperDetected;
        return out.fit_status;
    }
    ByteReader r(wire + 48u, static_cast<size_t>(payload_len));
    KvBridgeModel m;
    if (!read_geometry(r, m.spec.src) || !read_geometry(r, m.spec.tgt)) {
        out.fit_status = KvBridgeStatus::SerializationError;
        return out.fit_status;
    }
    if (!read_config(r, m.config)) {
        out.fit_status = KvBridgeStatus::SerializationError;
        return out.fit_status;
    }
    m.fit_status = static_cast<KvBridgeStatus>(
            static_cast<int32_t>(r.u32()));
    const uint32_t cal = r.u32();
    const uint32_t ra = r.u32();
    if (!r.ok || cal > 1u || ra > 1u) {
        out.fit_status = KvBridgeStatus::SerializationError;
        return out.fit_status;
    }
    m.calibrated = (cal != 0u);
    m.rotary_aligned = (ra != 0u);
    m.dataset_sha = r.str();
    m.params_sha = r.str();
    const uint32_t n_layers = r.u32();
    if (!r.ok || n_layers > kKvBridgeMaxLayers) {
        out.fit_status = KvBridgeStatus::SerializationError;
        return out.fit_status;
    }
    m.layers.resize(n_layers);
    for (uint32_t li = 0; li < n_layers; ++li) {
        if (!read_channel(r, m.layers[li].k) ||
            !read_channel(r, m.layers[li].v)) {
            out.fit_status = KvBridgeStatus::SerializationError;
            return out.fit_status;
        }
    }
    if (!r.ok || r.pos != static_cast<size_t>(payload_len)) {
        out.fit_status = KvBridgeStatus::SerializationError;
        return out.fit_status;
    }
    out = std::move(m);
    const KvBridgeStatus mv = verify_kv_bridge_model(out);
    if (mv != KvBridgeStatus::Ok) {
        out.fit_status = mv;
        return mv;
    }
    return KvBridgeStatus::Ok;
}

} // namespace kvb
} // namespace cyber_llama
