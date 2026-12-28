// Clean-room deterministic activation-aware weight quantization / calibration
// prototype (R277). Classical CPU numerical linear algebra and scalar affine
// quantization only; no quantum algorithm, no runtime RNG, no wall-clock
// dependence. See include/cyber_llama/weight_quant_calibrator.hpp.

#include "cyber_llama/weight_quant_calibrator.hpp"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <utility>
#include <vector>

namespace cyber_llama {
namespace weight_quant {

namespace {

// ---- self-contained FIPS 180-4 SHA-256 (clean-room), lowercase hex --------

class Sha256 {
public:
    Sha256() { reset(); }

    void update(const uint8_t * data, size_t len) noexcept {
        if (data == nullptr || len == 0u) return;
        total_bytes_ += static_cast<uint64_t>(len);
        size_t offset = 0u;
        if (buffer_len_ > 0u) {
            const size_t need = 64u - buffer_len_;
            const size_t take = len < need ? len : need;
            std::memcpy(buffer_ + buffer_len_, data, take);
            buffer_len_ += take;
            offset += take;
            if (buffer_len_ == 64u) {
                transform(buffer_);
                buffer_len_ = 0u;
            }
        }
        while (offset + 64u <= len) {
            transform(data + offset);
            offset += 64u;
        }
        if (offset < len) {
            const size_t rem = len - offset;
            std::memcpy(buffer_, data + offset, rem);
            buffer_len_ = rem;
        }
    }

    void final(uint8_t out[32]) noexcept {
        const uint64_t bit_len = total_bytes_ * 8u;
        buffer_[buffer_len_++] = 0x80u;
        if (buffer_len_ > 56u) {
            while (buffer_len_ < 64u) buffer_[buffer_len_++] = 0u;
            transform(buffer_);
            buffer_len_ = 0u;
        }
        while (buffer_len_ < 56u) buffer_[buffer_len_++] = 0u;
        uint8_t len_be[8];
        for (size_t i = 0; i < 8u; ++i) {
            len_be[7u - i] =
                static_cast<uint8_t>((bit_len >> (8u * i)) & 0xffu);
        }
        std::memcpy(buffer_ + 56u, len_be, 8u);
        transform(buffer_);
        buffer_len_ = 0u;
        for (size_t i = 0; i < 8u; ++i) {
            out[4u * i] =
                static_cast<uint8_t>((state_[i] >> 24) & 0xffu);
            out[4u * i + 1u] =
                static_cast<uint8_t>((state_[i] >> 16) & 0xffu);
            out[4u * i + 2u] =
                static_cast<uint8_t>((state_[i] >> 8) & 0xffu);
            out[4u * i + 3u] = static_cast<uint8_t>(state_[i] & 0xffu);
        }
    }

private:
    static uint32_t rotr(uint32_t x, uint32_t n) noexcept {
        return (x >> n) | (x << (32u - n));
    }

    void reset() noexcept {
        state_[0] = 0x6a09e667u;
        state_[1] = 0xbb67ae85u;
        state_[2] = 0x3c6ef372u;
        state_[3] = 0xa54ff53au;
        state_[4] = 0x510e527fu;
        state_[5] = 0x9b05688cu;
        state_[6] = 0x1f83d9abu;
        state_[7] = 0x5be0cd19u;
        total_bytes_ = 0u;
        buffer_len_ = 0u;
        std::memset(buffer_, 0, sizeof(buffer_));
    }

    void transform(const uint8_t block[64]) noexcept {
        static const uint32_t k[64] = {
            0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u,
            0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
            0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u,
            0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
            0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu,
            0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
            0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u,
            0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
            0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u,
            0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
            0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u,
            0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
            0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u,
            0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
            0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u,
            0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u,
        };

        uint32_t w[64];
        for (size_t i = 0; i < 16u; ++i) {
            w[i] = (static_cast<uint32_t>(block[4u * i]) << 24) |
                   (static_cast<uint32_t>(block[4u * i + 1u]) << 16) |
                   (static_cast<uint32_t>(block[4u * i + 2u]) << 8) |
                   static_cast<uint32_t>(block[4u * i + 3u]);
        }
        for (size_t i = 16u; i < 64u; ++i) {
            const uint32_t s0 = rotr(w[i - 15u], 7u) ^
                                rotr(w[i - 15u], 18u) ^
                                (w[i - 15u] >> 3u);
            const uint32_t s1 = rotr(w[i - 2u], 17u) ^
                                rotr(w[i - 2u], 19u) ^
                                (w[i - 2u] >> 10u);
            w[i] = w[i - 16u] + s0 + w[i - 7u] + s1;
        }

        uint32_t a = state_[0];
        uint32_t b = state_[1];
        uint32_t c = state_[2];
        uint32_t d = state_[3];
        uint32_t e = state_[4];
        uint32_t f = state_[5];
        uint32_t g = state_[6];
        uint32_t h = state_[7];

        for (size_t i = 0; i < 64u; ++i) {
            const uint32_t S1 = rotr(e, 6u) ^ rotr(e, 11u) ^ rotr(e, 25u);
            const uint32_t ch = (e & f) ^ ((~e) & g);
            const uint32_t temp1 = h + S1 + ch + k[i] + w[i];
            const uint32_t S0 = rotr(a, 2u) ^ rotr(a, 13u) ^ rotr(a, 22u);
            const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t temp2 = S0 + maj;

            h = g;
            g = f;
            f = e;
            e = d + temp1;
            d = c;
            c = b;
            b = a;
            a = temp1 + temp2;
        }

        state_[0] += a;
        state_[1] += b;
        state_[2] += c;
        state_[3] += d;
        state_[4] += e;
        state_[5] += f;
        state_[6] += g;
        state_[7] += h;
    }

    uint32_t state_[8];
    uint64_t total_bytes_;
    uint8_t buffer_[64];
    size_t buffer_len_;
};

std::string digest_to_hex(const uint8_t digest[32]) {
    static const char kHex[] = "0123456789abcdef";
    std::string out;
    out.resize(64u);
    for (size_t i = 0; i < 32u; ++i) {
        out[2u * i] = kHex[(digest[i] >> 4) & 0x0fu];
        out[2u * i + 1u] = kHex[digest[i] & 0x0fu];
    }
    return out;
}

// ---- canonical hash encoding helpers (endian-independent) -----------------

void sha_update_u32(Sha256 & h, uint32_t v) noexcept {
    uint8_t b[4];
    b[0] = static_cast<uint8_t>((v >> 24) & 0xffu);
    b[1] = static_cast<uint8_t>((v >> 16) & 0xffu);
    b[2] = static_cast<uint8_t>((v >> 8) & 0xffu);
    b[3] = static_cast<uint8_t>(v & 0xffu);
    h.update(b, sizeof(b));
}

void sha_update_u64(Sha256 & h, uint64_t v) noexcept {
    uint8_t b[8];
    for (size_t i = 0; i < 8u; ++i) {
        b[7u - i] = static_cast<uint8_t>((v >> (8u * i)) & 0xffu);
    }
    h.update(b, sizeof(b));
}

void sha_update_double(Sha256 & h, double v) noexcept {
    uint64_t bits = 0u;
    std::memcpy(&bits, &v, sizeof(bits));
    sha_update_u64(h, bits);
}

void sha_update_float(Sha256 & h, float v) noexcept {
    uint32_t bits = 0u;
    std::memcpy(&bits, &v, sizeof(bits));
    sha_update_u32(h, bits);
}

std::string sha_finish(Sha256 & h) {
    uint8_t digest[32];
    h.final(digest);
    return digest_to_hex(digest);
}

bool all_finite(const std::vector<float> & values) noexcept {
    for (float v : values) {
        if (!std::isfinite(v)) return false;
    }
    return true;
}

bool valid_method(Method method) noexcept {
    switch (method) {
    case Method::RoundToNearest:
    case Method::UniformControl:
    case Method::Awq:
    case Method::Gptq:
        return true;
    }
    return false;
}

bool valid_scheme(Scheme scheme) noexcept {
    switch (scheme) {
    case Scheme::Symmetric:
    case Scheme::Asymmetric:
        return true;
    }
    return false;
}

bool valid_status(Status status) noexcept {
    switch (status) {
    case Status::Ok:
    case Status::NoCalibration:
    case Status::InsufficientCalibration:
    case Status::ZeroImportance:
    case Status::MalformedSerialization:
    case Status::UnsupportedVersion:
    case Status::InvalidArgument:
    case Status::ShapeMismatch:
    case Status::NonFiniteInput:
    case Status::InvalidConfig:
    case Status::InvalidBits:
    case Status::OverflowLimit:
    case Status::ChecksumMismatch:
    case Status::DigestMismatch:
    case Status::TamperDetected:
    case Status::InternalError:
        return true;
    }
    return false;
}

void set_reason(std::string * reason, Status status) noexcept {
    if (reason != nullptr) *reason = status_reason(status);
}

std::string format_double(double v) {
    char buffer[64];
    std::snprintf(buffer, sizeof(buffer), "%.17g", v);
    return std::string(buffer);
}

std::string bool_token(bool v) { return v ? "1" : "0"; }

// ---- config hashing / validation ------------------------------------------

std::string compute_config_hash(const QuantConfig & cfg) {
    Sha256 h;
    sha_update_u32(h, 0x57514301u); // config domain tag
    sha_update_u32(h, static_cast<uint32_t>(cfg.method));
    sha_update_u32(h, static_cast<uint32_t>(cfg.scheme));
    sha_update_u32(h, static_cast<uint32_t>(cfg.bits));
    sha_update_u32(h, cfg.block_size);
    sha_update_u32(h, cfg.optimize_clip ? 1u : 0u);
    sha_update_u32(h, cfg.exact_fallback ? 1u : 0u);
    sha_update_u32(h, cfg.min_calibration_samples);
    sha_update_u32(h, static_cast<uint32_t>(cfg.clip_candidates.size()));
    for (double v : cfg.clip_candidates) sha_update_double(h, v);
    sha_update_u32(h, static_cast<uint32_t>(cfg.awq_alpha_candidates.size()));
    for (double v : cfg.awq_alpha_candidates) sha_update_double(h, v);
    sha_update_double(h, cfg.gptq_damping);
    sha_update_u64(h, static_cast<uint64_t>(cfg.max_elements));
    return sha_finish(h);
}

std::string compute_input_hash(const WeightMatrix & w) {
    Sha256 h;
    sha_update_u32(h, 0x57514302u); // input domain tag
    sha_update_u32(h, w.rows);
    sha_update_u32(h, w.cols);
    for (float v : w.values) sha_update_float(h, v);
    return sha_finish(h);
}

std::string compute_calibration_hash(const ActivationSamples & a) {
    Sha256 h;
    sha_update_u32(h, 0x57514303u); // calibration domain tag
    sha_update_u32(h, a.features);
    sha_update_u64(h, static_cast<uint64_t>(a.values.size()));
    for (float v : a.values) sha_update_float(h, v);
    return sha_finish(h);
}

std::string compute_params_hash(const QuantResult & r) {
    Sha256 h;
    sha_update_u32(h, 0x57514304u); // params domain tag
    sha_update_u32(h, static_cast<uint32_t>(r.method));
    sha_update_u32(h, static_cast<uint32_t>(r.scheme));
    sha_update_u32(h, static_cast<uint32_t>(r.bits));
    sha_update_u32(h, r.block_size);
    sha_update_double(h, r.awq_alpha);
    sha_update_u32(h, r.awq_alpha_index);
    sha_update_u32(h, r.used_exact_fallback ? 1u : 0u);
    sha_update_u32(h, r.hessian_fallback ? 1u : 0u);
    sha_update_u32(h, r.clip_optimized ? 1u : 0u);
    sha_update_u32(h, static_cast<uint32_t>(r.channel_scales.size()));
    for (double v : r.channel_scales) sha_update_double(h, v);
    sha_update_u32(h, static_cast<uint32_t>(r.diag_importance.size()));
    for (double v : r.diag_importance) sha_update_double(h, v);
    sha_update_u32(h, static_cast<uint32_t>(r.group_params.size()));
    for (const GroupParams & gp : r.group_params) {
        sha_update_u64(h, gp.element_start);
        sha_update_u64(h, gp.element_end);
        sha_update_u32(h, gp.row);
        sha_update_u32(h, gp.tensor_wide ? 1u : 0u);
        sha_update_u32(h, static_cast<uint32_t>(gp.bits));
        sha_update_u32(h, static_cast<uint32_t>(gp.scheme));
        sha_update_double(h, gp.scale);
        sha_update_double(h, gp.offset);
        sha_update_double(h, gp.clip_ratio);
        sha_update_u32(h, gp.clip_index);
    }
    return sha_finish(h);
}

std::string compute_codes_hash(const QuantResult & r) {
    Sha256 h;
    sha_update_u32(h, 0x57514305u); // codes domain tag
    sha_update_u32(h, r.rows);
    sha_update_u32(h, r.cols);
    for (int32_t code : r.codes) {
        sha_update_u32(h, static_cast<uint32_t>(code));
    }
    return sha_finish(h);
}

std::string compute_dequant_hash(const QuantResult & r) {
    Sha256 h;
    sha_update_u32(h, 0x57514306u); // dequant domain tag
    sha_update_u32(h, r.rows);
    sha_update_u32(h, r.cols);
    for (float v : r.dequantized) sha_update_float(h, v);
    return sha_finish(h);
}

// ---- quantization primitives ----------------------------------------------

struct Affine {
    double scale = 1.0;
    double offset = 0.0;
    int32_t lo = 0;
    int32_t hi = 0;
};

Affine make_affine(double vmin, double vmax, uint8_t bits, Scheme scheme,
                   double clip_ratio) {
    Affine p;
    if (scheme == Scheme::Symmetric) {
        const int32_t qmax = (1 << (bits - 1)) - 1;
        p.lo = -qmax;
        p.hi = qmax;
        p.offset = 0.0;
        if (vmin == vmax) {
            const double c = vmin;
            // Constant groups are reconstructed exactly: c/|c| = +/-1.
            p.scale = (c == 0.0) ? 1.0 : std::fabs(c);
        } else {
            const double absmax =
                std::max(std::fabs(vmin), std::fabs(vmax)) * clip_ratio;
            p.scale = (absmax > 0.0) ? (absmax / static_cast<double>(qmax))
                                     : 1.0;
        }
    } else {
        const int32_t qmax = (1 << bits) - 1;
        p.lo = 0;
        p.hi = qmax;
        if (vmin == vmax) {
            // code 0 with identity scale reconstructs the constant exactly.
            p.scale = 1.0;
            p.offset = vmin;
        } else {
            const double mid = 0.5 * (vmin + vmax);
            const double half = 0.5 * (vmax - vmin) * clip_ratio;
            const double lo_v = mid - half;
            const double hi_v = mid + half;
            const double scale =
                (hi_v - lo_v) / static_cast<double>(qmax);
            if (scale > 0.0 && std::isfinite(scale)) {
                p.scale = scale;
                p.offset = lo_v;
            } else {
                p.scale = 1.0;
                p.offset = vmin;
            }
        }
    }
    return p;
}

// Returns true when the code saturated (clipped at a quantizer limit).
bool quantize_value(double v, const Affine & p, Scheme scheme,
                    int32_t & code, double & deq) {
    const double t =
        (scheme == Scheme::Symmetric) ? (v / p.scale)
                                      : ((v - p.offset) / p.scale);
    bool saturated = false;
    const double qd = std::round(t);
    if (!(qd >= static_cast<double>(p.lo))) {
        code = p.lo;
        saturated = true;
    } else if (qd > static_cast<double>(p.hi)) {
        code = p.hi;
        saturated = true;
    } else {
        code = static_cast<int32_t>(qd);
    }
    deq = static_cast<double>(code) * p.scale +
          ((scheme == Scheme::Symmetric) ? 0.0 : p.offset);
    return saturated;
}

double weighted_error_from_dequant(const std::vector<float> & weights,
                                   const std::vector<float> & dequant,
                                   const std::vector<double> & h,
                                   uint32_t rows, uint32_t cols) {
    double sum = 0.0;
    for (uint32_t i = 0; i < rows; ++i) {
        const size_t base = static_cast<size_t>(i) * cols;
        for (uint32_t j = 0; j < cols; ++j) {
            const double d = static_cast<double>(weights[base + j]) -
                             static_cast<double>(dequant[base + j]);
            sum += h[j] * d * d;
        }
    }
    return sum;
}

// Calibration output squared error sum ||XW^T - XWq^T||_F^2.
double output_error_squared(const QuantRequest & req,
                            const std::vector<float> & dequant) {
    const uint32_t rows = req.weights.rows;
    const uint32_t cols = req.weights.cols;
    const uint32_t samples =
        static_cast<uint32_t>(req.activations.values.size() / cols);
    double num = 0.0;
    for (uint32_t s = 0u; s < samples; ++s) {
        const float * x =
            &req.activations.values[static_cast<size_t>(s) * cols];
        for (uint32_t i = 0u; i < rows; ++i) {
            const size_t base = static_cast<size_t>(i) * cols;
            double y = 0.0;
            double yq = 0.0;
            for (uint32_t j = 0u; j < cols; ++j) {
                const double xv = static_cast<double>(x[j]);
                y += static_cast<double>(req.weights.values[base + j]) * xv;
                yq += static_cast<double>(dequant[base + j]) * xv;
            }
            const double diff = y - yq;
            num += diff * diff;
        }
    }
    return num;
}

struct BuildOutput {
    std::vector<double> channel_scales;
    std::vector<GroupParams> groups;
    std::vector<int32_t> codes;
    std::vector<float> dequantized;
    double awq_alpha = 0.0;
    uint32_t awq_alpha_index = 0;
    bool hessian_fallback = false;
    bool clip_optimized = false;
    uint32_t saturated = 0;
};

uint32_t effective_block(const QuantRequest & req, const QuantConfig & cfg) {
    return cfg.block_size == 0u ? req.weights.cols : cfg.block_size;
}

double clip_for_index(const QuantConfig & cfg, uint32_t index) {
    if (!cfg.optimize_clip) return 1.0;
    if (index >= cfg.clip_candidates.size()) return 1.0;
    return cfg.clip_candidates[index];
}

void init_build_output(const QuantRequest & req, const QuantConfig & cfg,
                       BuildOutput & out) {
    const size_t elements =
        static_cast<size_t>(req.weights.rows) * req.weights.cols;
    out.channel_scales.assign(req.weights.cols, 1.0);
    out.codes.assign(elements, 0);
    out.dequantized.assign(elements, 0.0f);
    out.groups.clear();
    out.awq_alpha = 0.0;
    out.awq_alpha_index = 0u;
    out.hessian_fallback = false;
    out.clip_optimized = cfg.optimize_clip && !method_is_control(cfg.method);
    out.saturated = 0u;
}

// Per-row / per-block activation-blind round-to-nearest control.
BuildOutput build_rtn(const QuantRequest & req, const QuantConfig & cfg,
                      const std::vector<double> & h) {
    BuildOutput out;
    init_build_output(req, cfg, out);
    out.clip_optimized = false;
    const uint32_t rows = req.weights.rows;
    const uint32_t cols = req.weights.cols;
    const uint32_t bs = effective_block(req, cfg);
    for (uint32_t i = 0; i < rows; ++i) {
        for (uint32_t start = 0u; start < cols; start += bs) {
            const uint32_t end = start + bs;
            double vmin = std::numeric_limits<double>::infinity();
            double vmax = -std::numeric_limits<double>::infinity();
            for (uint32_t j = start; j < end; ++j) {
                const double v = static_cast<double>(
                    req.weights.values[static_cast<size_t>(i) * cols + j]);
                if (v < vmin) vmin = v;
                if (v > vmax) vmax = v;
            }
            const Affine p =
                make_affine(vmin, vmax, cfg.bits, cfg.scheme, 1.0);
            GroupParams gp;
            gp.element_start =
                static_cast<uint64_t>(i) * cols + start;
            gp.element_end = static_cast<uint64_t>(i) * cols + end;
            gp.row = i;
            gp.tensor_wide = false;
            gp.bits = cfg.bits;
            gp.scheme = cfg.scheme;
            gp.scale = p.scale;
            gp.offset = (cfg.scheme == Scheme::Symmetric) ? 0.0 : p.offset;
            gp.clip_ratio = 1.0;
            gp.clip_index = 0u;
            out.groups.push_back(gp);
            for (uint32_t j = start; j < end; ++j) {
                const size_t idx = static_cast<size_t>(i) * cols + j;
                const double v = static_cast<double>(req.weights.values[idx]);
                int32_t code = 0;
                double deq = 0.0;
                const bool sat = quantize_value(v, p, cfg.scheme, code, deq);
                if (sat) ++out.saturated;
                out.codes[idx] = code;
                out.dequantized[idx] = static_cast<float>(deq);
            }
        }
    }
    (void)h;
    return out;
}

// Per-tensor uniform global scale control.
BuildOutput build_uniform(const QuantRequest & req, const QuantConfig & cfg,
                          const std::vector<double> & h) {
    BuildOutput out;
    init_build_output(req, cfg, out);
    out.clip_optimized = false;
    const size_t elements =
        static_cast<size_t>(req.weights.rows) * req.weights.cols;
    double vmin = std::numeric_limits<double>::infinity();
    double vmax = -std::numeric_limits<double>::infinity();
    for (size_t idx = 0; idx < elements; ++idx) {
        const double v = static_cast<double>(req.weights.values[idx]);
        if (v < vmin) vmin = v;
        if (v > vmax) vmax = v;
    }
    const Affine p = make_affine(vmin, vmax, cfg.bits, cfg.scheme, 1.0);
    GroupParams gp;
    gp.element_start = 0u;
    gp.element_end = static_cast<uint64_t>(elements);
    gp.row = 0u;
    gp.tensor_wide = true;
    gp.bits = cfg.bits;
    gp.scheme = cfg.scheme;
    gp.scale = p.scale;
    gp.offset = (cfg.scheme == Scheme::Symmetric) ? 0.0 : p.offset;
    gp.clip_ratio = 1.0;
    gp.clip_index = 0u;
    out.groups.push_back(gp);
    for (size_t idx = 0; idx < elements; ++idx) {
        const double v = static_cast<double>(req.weights.values[idx]);
        int32_t code = 0;
        double deq = 0.0;
        const bool sat = quantize_value(v, p, cfg.scheme, code, deq);
        if (sat) ++out.saturated;
        out.codes[idx] = code;
        out.dequantized[idx] = static_cast<float>(deq);
    }
    (void)h;
    return out;
}

std::vector<double> awq_channel_scales(const std::vector<double> & h,
                                       double alpha, uint32_t cols) {
    std::vector<double> scales(cols, 1.0);
    if (alpha == 0.0 || cols == 0u) return scales;
    double max_h = 0.0;
    double min_h = std::numeric_limits<double>::infinity();
    for (double v : h) {
        if (v > max_h) max_h = v;
        if (v < min_h) min_h = v;
    }
    if (!(max_h > 0.0)) return scales;
    // Isotropic diagonal importance: honest parity, no scaling.
    if ((max_h - min_h) <= 1e-12 * max_h) return scales;
    const double floor_h = max_h * 1e-12;
    double log_sum = 0.0;
    std::vector<double> logs(cols, 0.0);
    for (uint32_t j = 0; j < cols; ++j) {
        const double hv = std::max(h[j], floor_h);
        logs[j] = std::log(hv);
        log_sum += logs[j];
    }
    const double mean_log = log_sum / static_cast<double>(cols);
    for (uint32_t j = 0; j < cols; ++j) {
        double s = std::exp(alpha * (logs[j] - mean_log));
        if (!std::isfinite(s) || s < 1e-3) s = 1e-3;
        if (s > 1e3) s = 1e3;
        scales[j] = s;
    }
    return scales;
}

// AWQ-like channel scaling + deterministic per-group clip optimization.
BuildOutput build_awq(const QuantRequest & req, const QuantConfig & cfg,
                      const std::vector<double> & h) {
    const uint32_t rows = req.weights.rows;
    const uint32_t cols = req.weights.cols;
    const uint32_t bs = effective_block(req, cfg);
    BuildOutput best;
    double best_error = std::numeric_limits<double>::infinity();
    bool have_best = false;

    for (size_t ai = 0; ai < cfg.awq_alpha_candidates.size(); ++ai) {
        const double alpha = cfg.awq_alpha_candidates[ai];
        BuildOutput cand;
        init_build_output(req, cfg, cand);
        cand.awq_alpha = alpha;
        cand.awq_alpha_index = static_cast<uint32_t>(ai);
        cand.channel_scales = awq_channel_scales(h, alpha, cols);

        for (uint32_t i = 0; i < rows; ++i) {
            for (uint32_t start = 0u; start < cols; start += bs) {
                const uint32_t end = start + bs;
                const size_t base = static_cast<size_t>(i) * cols;
                const size_t clip_count =
                    cfg.optimize_clip ? cfg.clip_candidates.size() : 1u;
                uint32_t best_clip_index = 0u;
                double best_clip_error =
                    std::numeric_limits<double>::infinity();
                Affine best_affine{};
                double best_clip_ratio = 1.0;

                for (size_t ci = 0; ci < clip_count; ++ci) {
                    const uint32_t clip_index =
                        cfg.optimize_clip ? static_cast<uint32_t>(ci) : 0u;
                    const double clip_ratio =
                        clip_for_index(cfg, clip_index);
                    double smin = std::numeric_limits<double>::infinity();
                    double smax = -std::numeric_limits<double>::infinity();
                    for (uint32_t j = start; j < end; ++j) {
                        const double s = cand.channel_scales[j];
                        const double v =
                            static_cast<double>(req.weights.values[base + j]) *
                            s;
                        if (v < smin) smin = v;
                        if (v > smax) smax = v;
                    }
                    const Affine p =
                        make_affine(smin, smax, cfg.bits, cfg.scheme,
                                    clip_ratio);
                    double err = 0.0;
                    for (uint32_t j = start; j < end; ++j) {
                        const double s = cand.channel_scales[j];
                        const double v =
                            static_cast<double>(req.weights.values[base + j]) *
                            s;
                        int32_t code = 0;
                        double deq_scaled = 0.0;
                        quantize_value(v, p, cfg.scheme, code, deq_scaled);
                        const double deq_orig = deq_scaled / s;
                        const double d =
                            static_cast<double>(req.weights.values[base + j]) -
                            deq_orig;
                        err += h[j] * d * d;
                    }
                    if (err < best_clip_error) {
                        best_clip_error = err;
                        best_clip_index = clip_index;
                        best_clip_ratio = clip_ratio;
                        best_affine = p;
                    }
                }

                GroupParams gp;
                gp.element_start =
                    static_cast<uint64_t>(i) * cols + start;
                gp.element_end = static_cast<uint64_t>(i) * cols + end;
                gp.row = i;
                gp.tensor_wide = false;
                gp.bits = cfg.bits;
                gp.scheme = cfg.scheme;
                gp.scale = best_affine.scale;
                gp.offset = (cfg.scheme == Scheme::Symmetric)
                                ? 0.0
                                : best_affine.offset;
                gp.clip_ratio = best_clip_ratio;
                gp.clip_index = best_clip_index;
                cand.groups.push_back(gp);

                for (uint32_t j = start; j < end; ++j) {
                    const size_t idx = base + j;
                    const double s = cand.channel_scales[j];
                    const double v =
                        static_cast<double>(req.weights.values[idx]) * s;
                    int32_t code = 0;
                    double deq_scaled = 0.0;
                    const bool sat =
                        quantize_value(v, best_affine, cfg.scheme, code,
                                       deq_scaled);
                    if (sat) ++cand.saturated;
                    cand.codes[idx] = code;
                    cand.dequantized[idx] =
                        static_cast<float>(deq_scaled / s);
                }
            }
        }

        const double err = weighted_error_from_dequant(
            req.weights.values, cand.dequantized, h, rows, cols);
        if (!have_best || err < best_error) {
            best_error = err;
            best = std::move(cand);
            have_best = true;
        }
    }
    if (!have_best) {
        init_build_output(req, cfg, best);
    }
    return best;
}

bool invert_spd(const std::vector<double> & hmat, uint32_t k,
                std::vector<double> & hinv) {
    hinv.assign(static_cast<size_t>(k) * k, 0.0);
    std::vector<double> l(static_cast<size_t>(k) * k, 0.0);
    for (uint32_t i = 0; i < k; ++i) {
        for (uint32_t j = 0u; j <= i; ++j) {
            double sum = hmat[static_cast<size_t>(i) * k + j];
            for (uint32_t m = 0u; m < j; ++m) {
                sum -= l[static_cast<size_t>(i) * k + m] *
                       l[static_cast<size_t>(j) * k + m];
            }
            if (i == j) {
                if (!(sum > 0.0) || !std::isfinite(sum)) return false;
                l[static_cast<size_t>(i) * k + j] = std::sqrt(sum);
            } else {
                const double diag_l = l[static_cast<size_t>(j) * k + j];
                if (!(diag_l > 0.0)) return false;
                l[static_cast<size_t>(i) * k + j] = sum / diag_l;
            }
        }
    }
    std::vector<double> linv(static_cast<size_t>(k) * k, 0.0);
    for (uint32_t i = 0; i < k; ++i) {
        const double diag_l = l[static_cast<size_t>(i) * k + i];
        if (!(diag_l > 0.0)) return false;
        linv[static_cast<size_t>(i) * k + i] = 1.0 / diag_l;
        for (uint32_t j = 0u; j < i; ++j) {
            double sum = 0.0;
            for (uint32_t m = j; m < i; ++m) {
                sum += l[static_cast<size_t>(i) * k + m] *
                       linv[static_cast<size_t>(m) * k + j];
            }
            linv[static_cast<size_t>(i) * k + j] = -sum / diag_l;
        }
    }
    for (uint32_t i = 0; i < k; ++i) {
        for (uint32_t j = 0u; j < k; ++j) {
            const uint32_t start = std::max(i, j);
            double sum = 0.0;
            for (uint32_t m = start; m < k; ++m) {
                sum += linv[static_cast<size_t>(m) * k + i] *
                       linv[static_cast<size_t>(m) * k + j];
            }
            hinv[static_cast<size_t>(i) * k + j] = sum;
        }
    }
    for (uint32_t i = 0; i < k; ++i) {
        for (uint32_t j = 0u; j < k; ++j) {
            if (!std::isfinite(hinv[static_cast<size_t>(i) * k + j])) {
                return false;
            }
        }
    }
    return true;
}

// GPTQ-like sequential column quantization with damped Hessian error
// compensation.
BuildOutput build_gptq(const QuantRequest & req, const QuantConfig & cfg,
                       const std::vector<double> & h) {
    const uint32_t rows = req.weights.rows;
    const uint32_t cols = req.weights.cols;
    const uint32_t samples =
        static_cast<uint32_t>(req.activations.values.size() / cols);
    const uint32_t bs = effective_block(req, cfg);
    BuildOutput out;
    init_build_output(req, cfg, out);
    out.clip_optimized = cfg.optimize_clip;

    // Full activation Hessian H = X^T X / N (bandwidth-bounded by caller).
    std::vector<double> hmat(static_cast<size_t>(cols) * cols, 0.0);
    for (uint32_t s = 0u; s < samples; ++s) {
        const float * x =
            &req.activations.values[static_cast<size_t>(s) * cols];
        for (uint32_t j = 0u; j < cols; ++j) {
            const double xj = static_cast<double>(x[j]);
            for (uint32_t k = j; k < cols; ++k) {
                hmat[static_cast<size_t>(j) * cols + k] +=
                    xj * static_cast<double>(x[k]);
            }
        }
    }
    for (uint32_t j = 0u; j < cols; ++j) {
        for (uint32_t k = j; k < cols; ++k) {
            const double v =
                hmat[static_cast<size_t>(j) * cols + k] /
                static_cast<double>(samples);
            hmat[static_cast<size_t>(j) * cols + k] = v;
            hmat[static_cast<size_t>(k) * cols + j] = v;
        }
    }
    double mean_diag = 0.0;
    for (uint32_t j = 0u; j < cols; ++j) {
        mean_diag += hmat[static_cast<size_t>(j) * cols + j];
    }
    mean_diag /= static_cast<double>(cols);
    const double damp_weight = std::max(cfg.gptq_damping, 1e-6);
    const double damp = damp_weight * std::max(mean_diag, 1e-30);
    for (uint32_t j = 0u; j < cols; ++j) {
        hmat[static_cast<size_t>(j) * cols + j] += damp;
    }

    std::vector<double> hinv;
    if (!invert_spd(hmat, cols, hinv)) {
        out.hessian_fallback = true;
        hinv.assign(static_cast<size_t>(cols) * cols, 0.0);
        for (uint32_t j = 0u; j < cols; ++j) {
            const double diag = h[j] + damp;
            hinv[static_cast<size_t>(j) * cols + j] =
                (diag > 0.0 && std::isfinite(diag)) ? (1.0 / diag) : 1.0;
        }
    }

    for (uint32_t i = 0; i < rows; ++i) {
        const size_t base = static_cast<size_t>(i) * cols;
        std::vector<double> wcur(cols, 0.0);
        for (uint32_t j = 0u; j < cols; ++j) {
            wcur[j] = static_cast<double>(req.weights.values[base + j]);
        }
        for (uint32_t start = 0u; start < cols; start += bs) {
            const uint32_t end = start + bs;
            const size_t clip_count =
                cfg.optimize_clip ? cfg.clip_candidates.size() : 1u;
            uint32_t best_clip_index = 0u;
            double best_clip_error = std::numeric_limits<double>::infinity();
            Affine best_affine{};
            double best_clip_ratio = 1.0;

            for (size_t ci = 0; ci < clip_count; ++ci) {
                const uint32_t clip_index =
                    cfg.optimize_clip ? static_cast<uint32_t>(ci) : 0u;
                const double clip_ratio = clip_for_index(cfg, clip_index);
                double vmin = std::numeric_limits<double>::infinity();
                double vmax = -std::numeric_limits<double>::infinity();
                for (uint32_t j = start; j < end; ++j) {
                    if (wcur[j] < vmin) vmin = wcur[j];
                    if (wcur[j] > vmax) vmax = wcur[j];
                }
                const Affine p =
                    make_affine(vmin, vmax, cfg.bits, cfg.scheme, clip_ratio);
                double err = 0.0;
                for (uint32_t j = start; j < end; ++j) {
                    int32_t code = 0;
                    double deq = 0.0;
                    quantize_value(wcur[j], p, cfg.scheme, code, deq);
                    const double d = wcur[j] - deq;
                    err += h[j] * d * d;
                }
                if (err < best_clip_error) {
                    best_clip_error = err;
                    best_clip_index = clip_index;
                    best_clip_ratio = clip_ratio;
                    best_affine = p;
                }
            }

            GroupParams gp;
            gp.element_start = static_cast<uint64_t>(base) + start;
            gp.element_end = static_cast<uint64_t>(base) + end;
            gp.row = i;
            gp.tensor_wide = false;
            gp.bits = cfg.bits;
            gp.scheme = cfg.scheme;
            gp.scale = best_affine.scale;
            gp.offset = (cfg.scheme == Scheme::Symmetric)
                            ? 0.0
                            : best_affine.offset;
            gp.clip_ratio = best_clip_ratio;
            gp.clip_index = best_clip_index;
            out.groups.push_back(gp);

            for (uint32_t j = start; j < end; ++j) {
                int32_t code = 0;
                double deq = 0.0;
                const bool sat = quantize_value(wcur[j], best_affine,
                                                cfg.scheme, code, deq);
                if (sat) ++out.saturated;
                out.codes[base + j] = code;
                out.dequantized[base + j] = static_cast<float>(deq);
                const double diff = wcur[j] - deq;
                const double invjj =
                    hinv[static_cast<size_t>(j) * cols + j];
                if (diff != 0.0 && invjj > 0.0 && j + 1u < cols) {
                    const double fac = diff / invjj;
                    const double * rowinv =
                        &hinv[static_cast<size_t>(j) * cols];
                    for (uint32_t k = j + 1u; k < cols; ++k) {
                        wcur[k] -= fac * rowinv[k];
                    }
                }
            }
        }
    }
    return out;
}

// ---- stats ----------------------------------------------------------------

void compute_stats(const QuantRequest & req, BuildOutput & built,
                   const std::vector<double> & h, QuantResult & out) {
    const uint32_t rows = req.weights.rows;
    const uint32_t cols = req.weights.cols;
    const size_t elements = static_cast<size_t>(rows) * cols;
    const uint32_t samples =
        static_cast<uint32_t>(req.activations.values.size() / cols);

    QuantStats & st = out.stats;
    st = QuantStats{};
    st.elements = static_cast<uint64_t>(elements);
    st.groups = static_cast<uint32_t>(built.groups.size());
    st.saturated_codes = built.saturated;

    double weight_sq = 0.0;
    double weight_err_sq = 0.0;
    double weighted_err = 0.0;
    double weighted_ref = 0.0;
    double max_abs = 0.0;
    for (uint32_t i = 0; i < rows; ++i) {
        const size_t base = static_cast<size_t>(i) * cols;
        for (uint32_t j = 0; j < cols; ++j) {
            const double w = static_cast<double>(req.weights.values[base + j]);
            const double dq =
                static_cast<double>(built.dequantized[base + j]);
            const double d = w - dq;
            const double ad = std::fabs(d);
            if (ad > max_abs) max_abs = ad;
            weight_sq += w * w;
            weight_err_sq += d * d;
            weighted_err += h[j] * d * d;
            weighted_ref += h[j] * w * w;
        }
    }
    st.weighted_error = weighted_err;
    st.weighted_reference = weighted_ref;
    st.max_abs_weight_error = max_abs;
    st.relative_weight_error =
        (weight_sq > 0.0) ? std::sqrt(weight_err_sq / weight_sq)
                          : (weight_err_sq > 0.0 ? 1.0 : 0.0);

    double out_num = 0.0;
    double out_den = 0.0;
    for (uint32_t s = 0u; s < samples; ++s) {
        const float * x =
            &req.activations.values[static_cast<size_t>(s) * cols];
        for (uint32_t i = 0u; i < rows; ++i) {
            const size_t base = static_cast<size_t>(i) * cols;
            double y = 0.0;
            double yq = 0.0;
            for (uint32_t j = 0u; j < cols; ++j) {
                const double xv = static_cast<double>(x[j]);
                y += static_cast<double>(req.weights.values[base + j]) * xv;
                yq += static_cast<double>(built.dequantized[base + j]) * xv;
            }
            const double diff = y - yq;
            out_num += diff * diff;
            out_den += y * y;
        }
    }
    st.output_mse = out_num / static_cast<double>(samples * rows);
    st.relative_output_error =
        (out_den > 0.0) ? std::sqrt(out_num / out_den)
                        : (out_num > 0.0 ? 1.0 : 0.0);

    uint32_t exact_groups = 0u;
    for (const GroupParams & gp : built.groups) {
        bool exact = true;
        if (gp.tensor_wide) {
            for (size_t idx = 0u; idx < elements; ++idx) {
                if (built.dequantized[idx] != req.weights.values[idx]) {
                    exact = false;
                    break;
                }
            }
        } else if (gp.element_end <= elements &&
                   gp.element_start < gp.element_end) {
            for (uint64_t idx = gp.element_start; idx < gp.element_end; ++idx) {
                if (built.dequantized[static_cast<size_t>(idx)] !=
                    req.weights.values[static_cast<size_t>(idx)]) {
                    exact = false;
                    break;
                }
            }
        } else {
            exact = false;
        }
        if (exact) ++exact_groups;
    }
    st.exact_groups = exact_groups;
    st.exact_reconstruction = (max_abs == 0.0);

    out.channel_scales = built.channel_scales;
    out.group_params = built.groups;
    out.codes = built.codes;
    out.dequantized = built.dequantized;
    out.awq_alpha = built.awq_alpha;
    out.awq_alpha_index = built.awq_alpha_index;
    out.hessian_fallback = built.hessian_fallback;
    out.clip_optimized = built.clip_optimized;
}

// ---- canonical body / sealing / parsing -----------------------------------

uint32_t sample_count_safe(const QuantRequest & req) {
    const uint32_t features = req.activations.features;
    if (features == 0u) return 0u;
    if (req.activations.values.size() % features != 0u) return 0u;
    const uint64_t n = req.activations.values.size() / features;
    return n > 0xffffffffULL ? 0xffffffffu
                             : static_cast<uint32_t>(n);
}

// Reusable canonical result body (everything before the checksum line). The
// caller must already have set status/reason/token and all fields.
std::string canonical_body(const QuantResult & r) {
    std::string s;
    s += "fmt=weight_quant_calibrator\n";
    s += "version=" + std::to_string(r.receipt_version) + "\n";
    s += "execution_class=" + r.execution_class + "\n";
    s += "status=" + std::to_string(static_cast<int32_t>(r.status)) +
         " reason=" + r.reason + " token=" + r.token + "\n";
    s += "method=" + std::string(method_name(r.method)) +
         " scheme=" + std::string(scheme_name(r.scheme)) +
         " bits=" + std::to_string(static_cast<unsigned>(r.bits)) +
         " block_size=" + std::to_string(r.block_size) + "\n";
    s += "layer=" + std::to_string(r.layer) +
         " tensor_id=" + std::to_string(r.tensor_id) +
         " rows=" + std::to_string(r.rows) +
         " cols=" + std::to_string(r.cols) +
         " samples=" + std::to_string(r.samples) + "\n";
    s += "awq_alpha=" + format_double(r.awq_alpha) +
         " awq_alpha_index=" + std::to_string(r.awq_alpha_index) +
         " used_exact_fallback=" + bool_token(r.used_exact_fallback) +
         " hessian_fallback=" + bool_token(r.hessian_fallback) +
         " clip_optimized=" + bool_token(r.clip_optimized) + "\n";
    s += "stats.elements=" + std::to_string(r.stats.elements) +
         " stats.groups=" + std::to_string(r.stats.groups) +
         " stats.exact_groups=" + std::to_string(r.stats.exact_groups) +
         " stats.saturated_codes=" +
         std::to_string(r.stats.saturated_codes) +
         " stats.exact_reconstruction=" +
         bool_token(r.stats.exact_reconstruction) + "\n";
    s += "stats.relative_output_error=" +
         format_double(r.stats.relative_output_error) + "\n";
    s += "stats.output_mse=" + format_double(r.stats.output_mse) + "\n";
    s += "stats.relative_weight_error=" +
         format_double(r.stats.relative_weight_error) + "\n";
    s += "stats.weighted_error=" + format_double(r.stats.weighted_error) +
         "\n";
    s += "stats.weighted_reference=" +
         format_double(r.stats.weighted_reference) + "\n";
    s += "stats.max_abs_weight_error=" +
         format_double(r.stats.max_abs_weight_error) + "\n";
    s += "input_sha256=" + r.input_sha256 + "\n";
    s += "calibration_sha256=" + r.calibration_sha256 + "\n";
    s += "config_sha256=" + r.config_sha256 + "\n";
    s += "params_sha256=" + r.params_sha256 + "\n";
    s += "codes_sha256=" + r.codes_sha256 + "\n";
    s += "dequant_sha256=" + r.dequant_sha256 + "\n";
    s += "channel_scales=" + std::to_string(r.channel_scales.size()) + "\n";
    for (size_t i = 0u; i < r.channel_scales.size(); ++i) {
        s += "channel_scale=" + std::to_string(i) + ":" +
             format_double(r.channel_scales[i]) + "\n";
    }
    s += "diag_importance=" + std::to_string(r.diag_importance.size()) + "\n";
    for (size_t i = 0u; i < r.diag_importance.size(); ++i) {
        s += "diag=" + std::to_string(i) + ":" +
             format_double(r.diag_importance[i]) + "\n";
    }
    s += "group_count=" + std::to_string(r.group_params.size()) + "\n";
    for (const GroupParams & gp : r.group_params) {
        s += "group=" + std::to_string(gp.element_start) + "|" +
             std::to_string(gp.element_end) + "|" +
             std::to_string(gp.row) + "|" +
             bool_token(gp.tensor_wide) + "|" +
             std::to_string(static_cast<unsigned>(gp.bits)) + "|" +
             std::string(scheme_name(gp.scheme)) + "|" +
             format_double(gp.scale) + "|" + format_double(gp.offset) + "|" +
             format_double(gp.clip_ratio) + "|" +
             std::to_string(gp.clip_index) + "\n";
    }
    return s;
}

std::string checksum_line(uint64_t checksum) {
    static const char kHex[] = "0123456789abcdef";
    std::string out = "checksum=";
    for (int i = 15; i >= 0; --i) {
        out.push_back(kHex[(checksum >> (4 * i)) & 0x0fu]);
    }
    return out;
}

void seal_result(QuantResult & r) {
    const std::string body = canonical_body(r);
    r.checksum = fnv1a64(body);
    r.digest = sha256_hex(body + checksum_line(r.checksum) + "\n");
}

std::vector<std::string> split_char(const std::string & text, char delim) {
    std::vector<std::string> parts;
    size_t start = 0u;
    while (true) {
        const size_t pos = text.find(delim, start);
        if (pos == std::string::npos) {
            parts.push_back(text.substr(start));
            break;
        }
        parts.push_back(text.substr(start, pos - start));
        start = pos + 1u;
    }
    return parts;
}

bool parse_u64_strict(const std::string & s, uint64_t & out) {
    if (s.empty()) return false;
    for (char c : s) {
        if (c < '0' || c > '9') return false;
    }
    errno = 0;
    char * end = nullptr;
    const unsigned long long v = std::strtoull(s.c_str(), &end, 10);
    if (errno != 0 || end == nullptr || *end != '\0') return false;
    out = static_cast<uint64_t>(v);
    return true;
}

bool parse_u32_strict(const std::string & s, uint32_t & out) {
    uint64_t v = 0u;
    if (!parse_u64_strict(s, v)) return false;
    if (v > 0xffffffffULL) return false;
    out = static_cast<uint32_t>(v);
    return true;
}

bool parse_i32_strict(const std::string & s, int32_t & out) {
    if (s.empty()) return false;
    size_t i = 0u;
    bool neg = false;
    if (s[0] == '-') {
        neg = true;
        i = 1u;
        if (i >= s.size()) return false;
    }
    uint64_t mag = 0u;
    for (; i < s.size(); ++i) {
        const char c = s[i];
        if (c < '0' || c > '9') return false;
        mag = mag * 10u + static_cast<uint64_t>(c - '0');
        if (mag > 0x80000000ULL) return false;
    }
    if (neg) {
        if (mag > 0x80000000ULL) return false;
        if (mag == 0x80000000ULL) {
            out = std::numeric_limits<int32_t>::min();
        } else {
            out = -static_cast<int32_t>(mag);
        }
    } else {
        if (mag > 0x7fffffffULL) return false;
        out = static_cast<int32_t>(mag);
    }
    return true;
}

bool parse_double_strict(const std::string & s, double & out) {
    if (s.empty()) return false;
    errno = 0;
    char * end = nullptr;
    const double v = std::strtod(s.c_str(), &end);
    if (errno != 0 || end == nullptr || *end != '\0') return false;
    if (!std::isfinite(v)) return false;
    out = v;
    return true;
}

bool parse_bool_strict(const std::string & s, bool & out) {
    if (s == "0") {
        out = false;
        return true;
    }
    if (s == "1") {
        out = true;
        return true;
    }
    return false;
}

bool is_hex_exact(const std::string & s, size_t len) {
    if (s.size() != len) return false;
    for (char c : s) {
        const bool digit = (c >= '0' && c <= '9');
        const bool lower = (c >= 'a' && c <= 'f');
        if (!digit && !lower) return false;
    }
    return true;
}

bool parse_key_values(const std::string & line,
                      const std::vector<std::string> & keys,
                      std::vector<std::string> & values,
                      bool allow_empty = false) {
    values.clear();
    size_t pos = 0u;
    for (size_t k = 0u; k < keys.size(); ++k) {
        if (k > 0u) {
            if (pos >= line.size() || line[pos] != ' ') return false;
            ++pos;
        }
        const std::string prefix = keys[k] + "=";
        if (line.compare(pos, prefix.size(), prefix) != 0) return false;
        pos += prefix.size();
        size_t end = line.find(' ', pos);
        if (end == std::string::npos) end = line.size();
        if (end == pos) {
            if (!allow_empty) return false;
            values.push_back(std::string());
        } else {
            values.push_back(line.substr(pos, end - pos));
        }
        pos = end;
    }
    return pos == line.size();
}

void set_parse_failure(QuantResult & out, Status st, std::string * reason) {
    out = QuantResult{};
    out.status = st;
    out.reason = status_reason(st);
    out.token = status_reason(st);
    out.receipt_version = kReceiptVersion;
    out.execution_class = execution_class();
    set_reason(reason, st);
}

} // namespace

// ---------------------------------------------------------------------------
// Public small helpers
// ---------------------------------------------------------------------------

const char * execution_class() noexcept {
    return "classical-cpu-deterministic";
}

const char * claim_notice() noexcept {
    return "synthetic-prototype: classical CPU activation-aware weight "
           "quantization/calibration; no quantum algorithm or speedup claim; "
           "synthetic fixtures are not live-model accuracy evidence";
}

uint64_t fnv1a64(const uint8_t * data, size_t len) noexcept {
    uint64_t hash = 14695981039346656037ULL;
    if (data == nullptr) return hash;
    for (size_t i = 0u; i < len; ++i) {
        hash ^= static_cast<uint64_t>(data[i]);
        hash *= 1099511628211ULL;
    }
    return hash;
}

uint64_t fnv1a64(const std::string & bytes) noexcept {
    return fnv1a64(reinterpret_cast<const uint8_t *>(bytes.data()),
                   bytes.size());
}

std::string sha256_hex(const std::string & bytes) {
    Sha256 h;
    h.update(reinterpret_cast<const uint8_t *>(bytes.data()), bytes.size());
    return sha_finish(h);
}

const char * status_reason(Status status) noexcept {
    switch (status) {
    case Status::Ok:
        return "OK";
    case Status::NoCalibration:
        return "NODATA:no-calibration";
    case Status::InsufficientCalibration:
        return "NODATA:insufficient-calibration";
    case Status::ZeroImportance:
        return "NODATA:zero-importance";
    case Status::MalformedSerialization:
        return "NODATA:malformed-serialization";
    case Status::UnsupportedVersion:
        return "NODATA:unsupported-version";
    case Status::InvalidArgument:
        return "RED:invalid-argument";
    case Status::ShapeMismatch:
        return "RED:shape-mismatch";
    case Status::NonFiniteInput:
        return "RED:non-finite-input";
    case Status::InvalidConfig:
        return "RED:invalid-config";
    case Status::InvalidBits:
        return "RED:invalid-bits";
    case Status::OverflowLimit:
        return "RED:overflow-limit";
    case Status::ChecksumMismatch:
        return "RED:checksum-mismatch";
    case Status::DigestMismatch:
        return "RED:tamper-detected";
    case Status::TamperDetected:
        return "RED:tamper-detected";
    case Status::InternalError:
        return "RED:internal-error";
    }
    return "RED:internal-error";
}

bool status_is_error(Status status) noexcept { return status != Status::Ok; }

bool status_is_nodata(Status status) noexcept {
    switch (status) {
    case Status::NoCalibration:
    case Status::InsufficientCalibration:
    case Status::ZeroImportance:
    case Status::MalformedSerialization:
    case Status::UnsupportedVersion:
        return true;
    default:
        return false;
    }
}

bool status_is_red(Status status) noexcept {
    return status_is_error(status) && !status_is_nodata(status);
}

const char * method_name(Method method) noexcept {
    switch (method) {
    case Method::RoundToNearest:
        return "round_to_nearest";
    case Method::UniformControl:
        return "uniform_control";
    case Method::Awq:
        return "awq";
    case Method::Gptq:
        return "gptq";
    }
    return "unknown";
}

bool method_from_name(const std::string & name, Method & out) noexcept {
    if (name == "round_to_nearest") {
        out = Method::RoundToNearest;
        return true;
    }
    if (name == "uniform_control") {
        out = Method::UniformControl;
        return true;
    }
    if (name == "awq") {
        out = Method::Awq;
        return true;
    }
    if (name == "gptq") {
        out = Method::Gptq;
        return true;
    }
    return false;
}

bool method_is_control(Method method) noexcept {
    return method == Method::RoundToNearest ||
           method == Method::UniformControl;
}

const char * scheme_name(Scheme scheme) noexcept {
    switch (scheme) {
    case Scheme::Symmetric:
        return "symmetric";
    case Scheme::Asymmetric:
        return "asymmetric";
    }
    return "unknown";
}

bool scheme_from_name(const std::string & name, Scheme & out) noexcept {
    if (name == "symmetric") {
        out = Scheme::Symmetric;
        return true;
    }
    if (name == "asymmetric") {
        out = Scheme::Asymmetric;
        return true;
    }
    return false;
}

// ---------------------------------------------------------------------------
// Validation
// ---------------------------------------------------------------------------

Status validate_config(const QuantConfig & cfg, uint32_t cols,
                       std::string * reason) noexcept {
    Status st = Status::Ok;
    if (!valid_method(cfg.method) || !valid_scheme(cfg.scheme)) {
        st = Status::InvalidConfig;
    } else if (cfg.bits != 4u && cfg.bits != 8u) {
        st = Status::InvalidBits;
    } else if (cfg.min_calibration_samples < 1u ||
               cfg.min_calibration_samples > kHardMaxSamples) {
        st = Status::InvalidConfig;
    } else if (!std::isfinite(cfg.gptq_damping) ||
               cfg.gptq_damping < 0.0 || cfg.gptq_damping > 1e6) {
        st = Status::InvalidConfig;
    } else if (cfg.max_elements == 0u ||
               cfg.max_elements > kHardMaxElements) {
        st = Status::InvalidConfig;
    } else if (cfg.clip_candidates.empty()) {
        st = Status::InvalidConfig;
    } else if (cfg.awq_alpha_candidates.empty()) {
        st = Status::InvalidConfig;
    } else if (cols > 0u && cfg.block_size > 0u &&
               (cfg.block_size > cols || (cols % cfg.block_size) != 0u)) {
        st = Status::InvalidConfig;
    } else {
        for (double v : cfg.clip_candidates) {
            if (!std::isfinite(v) || v < kMinClipRatio || v > 1.0) {
                st = Status::InvalidConfig;
                break;
            }
        }
        if (st == Status::Ok) {
            for (double v : cfg.awq_alpha_candidates) {
                if (!std::isfinite(v) || v < 0.0 || v > 1.0) {
                    st = Status::InvalidConfig;
                    break;
                }
            }
        }
    }
    if (st != Status::Ok) set_reason(reason, st);
    return st;
}

Status validate_request(const QuantRequest & req, const QuantConfig & cfg,
                        std::string * reason) noexcept {
    const WeightMatrix & w = req.weights;
    Status st = Status::Ok;
    if (w.rows == 0u || w.cols == 0u) {
        st = Status::InvalidArgument;
    } else if (w.rows > kHardMaxRows || w.cols > kHardMaxCols) {
        st = Status::OverflowLimit;
    } else if (cfg.max_elements == 0u ||
               cfg.max_elements > kHardMaxElements) {
        st = Status::InvalidConfig;
    } else {
        const uint64_t elements =
            static_cast<uint64_t>(w.rows) * static_cast<uint64_t>(w.cols);
        if (elements > static_cast<uint64_t>(cfg.max_elements)) {
            st = Status::OverflowLimit;
        } else if (w.values.size() != static_cast<size_t>(elements)) {
            st = Status::ShapeMismatch;
        }
    }
    if (st == Status::Ok) {
        st = validate_config(cfg, w.cols, nullptr);
    }
    if (st == Status::Ok && !all_finite(w.values)) {
        st = Status::NonFiniteInput;
    }
    if (st == Status::Ok && cfg.method == Method::Gptq &&
        w.cols > kMaxGptqFeatures) {
        st = Status::OverflowLimit;
    }
    if (st == Status::Ok) {
        const ActivationSamples & a = req.activations;
        if (a.values.empty()) {
            st = Status::NoCalibration;
        } else if (a.features == 0u || a.features != w.cols) {
            st = Status::ShapeMismatch;
        } else if (a.values.size() % a.features != 0u) {
            st = Status::ShapeMismatch;
        } else {
            const uint64_t samples = a.values.size() / a.features;
            if (samples == 0u) {
                st = Status::NoCalibration;
            } else if (samples > kHardMaxSamples ||
                       a.values.size() > cfg.max_elements) {
                st = Status::OverflowLimit;
            } else if (samples < cfg.min_calibration_samples) {
                st = Status::InsufficientCalibration;
            }
        }
    }
    if (st == Status::Ok && !all_finite(req.activations.values)) {
        st = Status::NonFiniteInput;
    }
    if (st != Status::Ok) set_reason(reason, st);
    return st;
}

Status compute_diagonal_hessian(const ActivationSamples & activations,
                                DiagonalHessian & out,
                                std::string * reason) noexcept {
    out = DiagonalHessian{};
    Status st = Status::Ok;
    if (activations.values.empty()) {
        st = Status::NoCalibration;
    } else if (activations.features == 0u) {
        st = Status::ShapeMismatch;
    } else if (activations.values.size() % activations.features != 0u) {
        st = Status::ShapeMismatch;
    } else if (activations.features > kHardMaxCols) {
        st = Status::OverflowLimit;
    } else {
        const uint64_t samples =
            activations.values.size() / activations.features;
        if (samples == 0u) {
            st = Status::NoCalibration;
        } else if (samples > kHardMaxSamples ||
                   activations.values.size() > kHardMaxElements) {
            st = Status::OverflowLimit;
        }
    }
    if (st == Status::Ok && !all_finite(activations.values)) {
        st = Status::NonFiniteInput;
    }
    if (st != Status::Ok) {
        out.status = st;
        out.reason = status_reason(st);
        set_reason(reason, st);
        return st;
    }
    const uint32_t features = activations.features;
    const uint32_t samples = static_cast<uint32_t>(
        activations.values.size() / features);
    std::vector<double> importance(features, 0.0);
    for (uint32_t s = 0u; s < samples; ++s) {
        const float * row =
            &activations.values[static_cast<size_t>(s) * features];
        for (uint32_t j = 0u; j < features; ++j) {
            const double v = static_cast<double>(row[j]);
            importance[j] += v * v;
        }
    }
    double total = 0.0;
    for (uint32_t j = 0u; j < features; ++j) {
        importance[j] /= static_cast<double>(samples);
        total += importance[j];
    }
    if (!(total > 0.0) || !std::isfinite(total)) {
        out.status = Status::ZeroImportance;
        out.reason = status_reason(Status::ZeroImportance);
        out.features = features;
        out.samples = samples;
        set_reason(reason, Status::ZeroImportance);
        return Status::ZeroImportance;
    }
    out.status = Status::Ok;
    out.reason = "OK";
    out.features = features;
    out.samples = samples;
    out.importance = std::move(importance);
    out.total_importance = total;
    return Status::Ok;
}

// ---------------------------------------------------------------------------
// Quantization
// ---------------------------------------------------------------------------

Status quantize(const QuantRequest & req, const QuantConfig & cfg,
                QuantResult & out) noexcept {
    out = QuantResult{};
    out.receipt_version = kReceiptVersion;
    out.execution_class = execution_class();
    out.method = valid_method(cfg.method) ? cfg.method : Method::RoundToNearest;
    out.scheme = valid_scheme(cfg.scheme) ? cfg.scheme : Scheme::Symmetric;
    out.bits = (cfg.bits == 4u || cfg.bits == 8u) ? cfg.bits : 0u;
    out.block_size = cfg.block_size;
    out.layer = req.layer;
    out.tensor_id = req.tensor_id;
    out.rows = req.weights.rows;
    out.cols = req.weights.cols;
    out.samples = sample_count_safe(req);

    const Status vst = validate_request(req, cfg, nullptr);
    if (vst != Status::Ok) {
        out.status = vst;
        out.reason = status_reason(vst);
        out.token = status_reason(vst);
        seal_result(out);
        return vst;
    }

    DiagonalHessian diag;
    const Status hst =
        compute_diagonal_hessian(req.activations, diag, nullptr);
    if (hst != Status::Ok) {
        out.status = hst;
        out.reason = status_reason(hst);
        out.token = status_reason(hst);
        seal_result(out);
        return hst;
    }

    out.input_sha256 = compute_input_hash(req.weights);
    out.calibration_sha256 = compute_calibration_hash(req.activations);
    out.config_sha256 = compute_config_hash(cfg);

    BuildOutput built;
    switch (cfg.method) {
    case Method::RoundToNearest:
        built = build_rtn(req, cfg, diag.importance);
        break;
    case Method::UniformControl:
        built = build_uniform(req, cfg, diag.importance);
        break;
    case Method::Awq:
        built = build_awq(req, cfg, diag.importance);
        break;
    case Method::Gptq:
        built = build_gptq(req, cfg, diag.importance);
        break;
    }

    const double built_output_error =
        output_error_squared(req, built.dequantized);
    bool used_fallback = false;
    if (cfg.exact_fallback && !method_is_control(cfg.method)) {
        BuildOutput rtn = build_rtn(req, cfg, diag.importance);
        const double rtn_output_error =
            output_error_squared(req, rtn.dequantized);
        // Fall back to RTN when the activation-aware result is worse on the
        // actual calibration output objective (which accounts for cross-term
        // Hessian compensation, unlike the diagonal proxy).
        if (!std::isfinite(built_output_error) ||
            built_output_error > rtn_output_error) {
            built = std::move(rtn);
            built.awq_alpha = 0.0;
            built.awq_alpha_index = 0u;
            built.hessian_fallback = false;
            built.clip_optimized = false;
            used_fallback = true;
        }
    }

    out.status = Status::Ok;
    out.reason = "OK";
    out.token = "OK";
    out.used_exact_fallback = used_fallback;
    out.diag_importance = diag.importance;
    compute_stats(req, built, diag.importance, out);

    // Validate all outputs are finite before sealing.
    for (double v : out.channel_scales) {
        if (!std::isfinite(v) || !(v > 0.0)) {
            out = QuantResult{};
            out.receipt_version = kReceiptVersion;
            out.execution_class = execution_class();
            out.status = Status::InternalError;
            out.reason = status_reason(Status::InternalError);
            out.token = out.reason;
            seal_result(out);
            return Status::InternalError;
        }
    }
    for (const GroupParams & gp : out.group_params) {
        if (!std::isfinite(gp.scale) || !(gp.scale > 0.0) ||
            !std::isfinite(gp.offset) ||
            !std::isfinite(gp.clip_ratio)) {
            out = QuantResult{};
            out.receipt_version = kReceiptVersion;
            out.execution_class = execution_class();
            out.status = Status::InternalError;
            out.reason = status_reason(Status::InternalError);
            out.token = out.reason;
            seal_result(out);
            return Status::InternalError;
        }
    }

    out.params_sha256 = compute_params_hash(out);
    out.codes_sha256 = compute_codes_hash(out);
    out.dequant_sha256 = compute_dequant_hash(out);
    seal_result(out);
    return Status::Ok;
}

Status compare_controls(const QuantRequest & req, const QuantConfig & cfg,
                        ControlComparison & out,
                        std::string * reason) noexcept {
    out = ControlComparison{};
    out.bits = cfg.bits;
    out.scheme = cfg.scheme;
    QuantResult method_res;
    const Status mst = quantize(req, cfg, method_res);
    out.method_result = method_res;
    if (mst != Status::Ok) {
        out.status = mst;
        out.reason = status_reason(mst);
        set_reason(reason, mst);
        return mst;
    }
    QuantConfig rtn_cfg = cfg;
    rtn_cfg.method = Method::RoundToNearest;
    QuantResult rtn_res;
    const Status rst = quantize(req, rtn_cfg, rtn_res);
    out.rtn_control = rtn_res;
    if (rst != Status::Ok) {
        out.status = rst;
        out.reason = status_reason(rst);
        set_reason(reason, rst);
        return rst;
    }
    QuantConfig uni_cfg = cfg;
    uni_cfg.method = Method::UniformControl;
    QuantResult uni_res;
    const Status ust = quantize(req, uni_cfg, uni_res);
    out.uniform_control = uni_res;
    if (ust != Status::Ok) {
        out.status = ust;
        out.reason = status_reason(ust);
        set_reason(reason, ust);
        return ust;
    }
    out.status = Status::Ok;
    out.reason = "OK";
    out.method_output_error = method_res.stats.relative_output_error;
    out.rtn_output_error = rtn_res.stats.relative_output_error;
    out.uniform_output_error = uni_res.stats.relative_output_error;
    out.gain_vs_rtn =
        (out.rtn_output_error > 0.0)
            ? ((out.rtn_output_error - out.method_output_error) /
               out.rtn_output_error)
            : 0.0;
    out.gain_vs_uniform =
        (out.uniform_output_error > 0.0)
            ? ((out.uniform_output_error - out.method_output_error) /
               out.uniform_output_error)
            : 0.0;
    return Status::Ok;
}

// ---------------------------------------------------------------------------
// Serialization / deserialization / verification
// ---------------------------------------------------------------------------

Status serialize_result(const QuantResult & result, std::string & text,
                        std::string * reason) noexcept {
    const std::string body = canonical_body(result);
    const uint64_t expected_checksum = fnv1a64(body);
    const std::string expected_digest =
        sha256_hex(body + checksum_line(expected_checksum) + "\n");
    if (result.checksum != expected_checksum ||
        result.digest != expected_digest) {
        text.clear();
        set_reason(reason, Status::TamperDetected);
        return Status::TamperDetected;
    }
    text = body + checksum_line(expected_checksum) + "\nsha256=" +
           expected_digest + "\n";
    return Status::Ok;
}

Status deserialize_result(const std::string & text, QuantResult & out,
                          std::string * reason) noexcept {
    out = QuantResult{};
    out.receipt_version = kReceiptVersion;
    out.execution_class = execution_class();
    if (text.size() < 32u || text.back() != '\n') {
        set_parse_failure(out, Status::MalformedSerialization, reason);
        return Status::MalformedSerialization;
    }
    // Split into the canonical body, checksum line and sha line.
    const size_t sha_nl = text.rfind('\n', text.size() - 2u);
    if (sha_nl == std::string::npos) {
        set_parse_failure(out, Status::MalformedSerialization, reason);
        return Status::MalformedSerialization;
    }
    const std::string sha_line =
        text.substr(sha_nl + 1u, text.size() - 1u - (sha_nl + 1u));
    const std::string prefix = text.substr(0u, sha_nl + 1u);
    if (sha_line.compare(0u, 7u, "sha256=") != 0 ||
        !is_hex_exact(sha_line.substr(7u), 64u)) {
        set_parse_failure(out, Status::MalformedSerialization, reason);
        return Status::MalformedSerialization;
    }
    const std::string sha_hex = sha_line.substr(7u);

    if (prefix.size() < 2u) {
        set_parse_failure(out, Status::MalformedSerialization, reason);
        return Status::MalformedSerialization;
    }
    const size_t cks_nl = prefix.rfind('\n', prefix.size() - 2u);
    if (cks_nl == std::string::npos) {
        set_parse_failure(out, Status::MalformedSerialization, reason);
        return Status::MalformedSerialization;
    }
    const std::string cks_line =
        prefix.substr(cks_nl + 1u, prefix.size() - 1u - (cks_nl + 1u));
    const std::string body = prefix.substr(0u, cks_nl + 1u);
    if (cks_line.compare(0u, 9u, "checksum=") != 0 ||
        !is_hex_exact(cks_line.substr(9u), 16u)) {
        set_parse_failure(out, Status::MalformedSerialization, reason);
        return Status::MalformedSerialization;
    }

    // Pre-check format/version before checksum verification so an unsupported
    // version is reported as typed NODATA.
    const size_t first_nl = body.find('\n');
    if (first_nl == std::string::npos ||
        body.compare(0u, 4u, "fmt=") != 0 ||
        body.substr(0u, first_nl) != "fmt=weight_quant_calibrator") {
        set_parse_failure(out, Status::MalformedSerialization, reason);
        return Status::MalformedSerialization;
    }
    const size_t second_nl = body.find('\n', first_nl + 1u);
    if (second_nl == std::string::npos) {
        set_parse_failure(out, Status::MalformedSerialization, reason);
        return Status::MalformedSerialization;
    }
    const std::string ver_line =
        body.substr(first_nl + 1u, second_nl - (first_nl + 1u));
    uint32_t version = 0u;
    if (ver_line.compare(0u, 8u, "version=") != 0 ||
        !parse_u32_strict(ver_line.substr(8u), version)) {
        set_parse_failure(out, Status::MalformedSerialization, reason);
        return Status::MalformedSerialization;
    }
    if (version != kReceiptVersion) {
        set_parse_failure(out, Status::UnsupportedVersion, reason);
        return Status::UnsupportedVersion;
    }

    uint64_t parsed_checksum = 0u;
    {
        const std::string hex = cks_line.substr(9u);
        parsed_checksum = 0u;
        for (char c : hex) {
            parsed_checksum <<= 4u;
            parsed_checksum |= static_cast<uint64_t>(
                c <= '9' ? (c - '0') : (c - 'a' + 10));
        }
    }
    if (parsed_checksum != fnv1a64(body)) {
        set_parse_failure(out, Status::ChecksumMismatch, reason);
        return Status::ChecksumMismatch;
    }
    if (sha_hex != sha256_hex(body + cks_line + "\n")) {
        set_parse_failure(out, Status::DigestMismatch, reason);
        return Status::DigestMismatch;
    }

    // Parse every body line strictly in canonical order.
    std::vector<std::string> lines = split_char(body, '\n');
    if (!lines.empty() && lines.back().empty()) lines.pop_back();
    size_t li = 0u;
    auto next_line = [&]() -> const std::string * {
        if (li >= lines.size()) return nullptr;
        return &lines[li++];
    };
    std::vector<std::string> vals;
    const std::string * line = next_line();
    if (line == nullptr) {
        set_parse_failure(out, Status::MalformedSerialization, reason);
        return Status::MalformedSerialization;
    }
    // fmt, version already checked.
    line = next_line();
    if (line == nullptr) {
        set_parse_failure(out, Status::MalformedSerialization, reason);
        return Status::MalformedSerialization;
    }
    line = next_line();
    if (line == nullptr ||
        !parse_key_values(*line, {"execution_class"}, vals) ||
        vals[0] != execution_class()) {
        set_parse_failure(out, Status::MalformedSerialization, reason);
        return Status::MalformedSerialization;
    }
    line = next_line();
    if (line == nullptr ||
        !parse_key_values(*line, {"status", "reason", "token"}, vals)) {
        set_parse_failure(out, Status::MalformedSerialization, reason);
        return Status::MalformedSerialization;
    }
    {
        int32_t status_int = 0;
        if (!parse_i32_strict(vals[0], status_int) ||
            !valid_status(static_cast<Status>(status_int))) {
            set_parse_failure(out, Status::MalformedSerialization, reason);
            return Status::MalformedSerialization;
        }
        out.status = static_cast<Status>(status_int);
        out.reason = vals[1];
        out.token = vals[2];
    }
    const std::string expected_token_print = status_reason(out.status);
    if (out.reason != expected_token_print ||
        out.token != expected_token_print) {
        set_parse_failure(out, Status::MalformedSerialization, reason);
        return Status::MalformedSerialization;
    }

    line = next_line();
    if (line == nullptr ||
        !parse_key_values(*line, {"method", "scheme", "bits", "block_size"},
                          vals)) {
        set_parse_failure(out, Status::MalformedSerialization, reason);
        return Status::MalformedSerialization;
    }
    if (!method_from_name(vals[0], out.method) ||
        !scheme_from_name(vals[1], out.scheme)) {
        set_parse_failure(out, Status::MalformedSerialization, reason);
        return Status::MalformedSerialization;
    }
    {
        uint32_t bits = 0u;
        if (!parse_u32_strict(vals[2], bits) || bits > 255u ||
            !parse_u32_strict(vals[3], out.block_size)) {
            set_parse_failure(out, Status::MalformedSerialization, reason);
            return Status::MalformedSerialization;
        }
        out.bits = static_cast<uint8_t>(bits);
    }
    if (out.status == Status::Ok && out.bits != 4u && out.bits != 8u) {
        set_parse_failure(out, Status::MalformedSerialization, reason);
        return Status::MalformedSerialization;
    }

    line = next_line();
    if (line == nullptr ||
        !parse_key_values(*line,
                          {"layer", "tensor_id", "rows", "cols", "samples"},
                          vals)) {
        set_parse_failure(out, Status::MalformedSerialization, reason);
        return Status::MalformedSerialization;
    }
    if (!parse_u64_strict(vals[0], out.layer) ||
        !parse_u64_strict(vals[1], out.tensor_id) ||
        !parse_u32_strict(vals[2], out.rows) ||
        !parse_u32_strict(vals[3], out.cols) ||
        !parse_u32_strict(vals[4], out.samples)) {
        set_parse_failure(out, Status::MalformedSerialization, reason);
        return Status::MalformedSerialization;
    }
    if (out.status == Status::Ok &&
        (out.rows > kHardMaxRows || out.cols > kHardMaxCols ||
         out.samples > kHardMaxSamples)) {
        set_parse_failure(out, Status::MalformedSerialization, reason);
        return Status::MalformedSerialization;
    }

    line = next_line();
    if (line == nullptr ||
        !parse_key_values(*line,
                          {"awq_alpha", "awq_alpha_index",
                           "used_exact_fallback", "hessian_fallback",
                           "clip_optimized"},
                          vals)) {
        set_parse_failure(out, Status::MalformedSerialization, reason);
        return Status::MalformedSerialization;
    }
    if (!parse_double_strict(vals[0], out.awq_alpha) ||
        !parse_u32_strict(vals[1], out.awq_alpha_index) ||
        !parse_bool_strict(vals[2], out.used_exact_fallback) ||
        !parse_bool_strict(vals[3], out.hessian_fallback) ||
        !parse_bool_strict(vals[4], out.clip_optimized)) {
        set_parse_failure(out, Status::MalformedSerialization, reason);
        return Status::MalformedSerialization;
    }

    line = next_line();
    if (line == nullptr ||
        !parse_key_values(*line,
                          {"stats.elements", "stats.groups",
                           "stats.exact_groups", "stats.saturated_codes",
                           "stats.exact_reconstruction"},
                          vals)) {
        set_parse_failure(out, Status::MalformedSerialization, reason);
        return Status::MalformedSerialization;
    }
    if (!parse_u64_strict(vals[0], out.stats.elements) ||
        !parse_u32_strict(vals[1], out.stats.groups) ||
        !parse_u32_strict(vals[2], out.stats.exact_groups) ||
        !parse_u32_strict(vals[3], out.stats.saturated_codes) ||
        !parse_bool_strict(vals[4], out.stats.exact_reconstruction)) {
        set_parse_failure(out, Status::MalformedSerialization, reason);
        return Status::MalformedSerialization;
    }

    const char * stat_keys[6] = {
        "stats.relative_output_error", "stats.output_mse",
        "stats.relative_weight_error",   "stats.weighted_error",
        "stats.weighted_reference",      "stats.max_abs_weight_error",
    };
    double * stat_ptrs[6] = {
        &out.stats.relative_output_error,
        &out.stats.output_mse,
        &out.stats.relative_weight_error,
        &out.stats.weighted_error,
        &out.stats.weighted_reference,
        &out.stats.max_abs_weight_error,
    };
    for (size_t k = 0u; k < 6u; ++k) {
        line = next_line();
        if (line == nullptr ||
            !parse_key_values(*line, {stat_keys[k]}, vals) ||
            !parse_double_strict(vals[0], *stat_ptrs[k])) {
            set_parse_failure(out, Status::MalformedSerialization, reason);
            return Status::MalformedSerialization;
        }
    }
    if (out.stats.relative_output_error < 0.0 ||
        out.stats.output_mse < 0.0 ||
        out.stats.relative_weight_error < 0.0 ||
        out.stats.weighted_error < 0.0 ||
        out.stats.weighted_reference < 0.0 ||
        out.stats.max_abs_weight_error < 0.0) {
        set_parse_failure(out, Status::MalformedSerialization, reason);
        return Status::MalformedSerialization;
    }

    line = next_line();
    if (line == nullptr ||
        !parse_key_values(*line, {"input_sha256"}, vals, true)) {
        set_parse_failure(out, Status::MalformedSerialization, reason);
        return Status::MalformedSerialization;
    }
    out.input_sha256 = vals[0];
    line = next_line();
    if (line == nullptr ||
        !parse_key_values(*line, {"calibration_sha256"}, vals, true)) {
        set_parse_failure(out, Status::MalformedSerialization, reason);
        return Status::MalformedSerialization;
    }
    out.calibration_sha256 = vals[0];
    line = next_line();
    if (line == nullptr ||
        !parse_key_values(*line, {"config_sha256"}, vals, true)) {
        set_parse_failure(out, Status::MalformedSerialization, reason);
        return Status::MalformedSerialization;
    }
    out.config_sha256 = vals[0];
    line = next_line();
    if (line == nullptr ||
        !parse_key_values(*line, {"params_sha256"}, vals, true)) {
        set_parse_failure(out, Status::MalformedSerialization, reason);
        return Status::MalformedSerialization;
    }
    out.params_sha256 = vals[0];
    line = next_line();
    if (line == nullptr ||
        !parse_key_values(*line, {"codes_sha256"}, vals, true)) {
        set_parse_failure(out, Status::MalformedSerialization, reason);
        return Status::MalformedSerialization;
    }
    out.codes_sha256 = vals[0];
    line = next_line();
    if (line == nullptr ||
        !parse_key_values(*line, {"dequant_sha256"}, vals, true)) {
        set_parse_failure(out, Status::MalformedSerialization, reason);
        return Status::MalformedSerialization;
    }
    out.dequant_sha256 = vals[0];

    const bool hashes_valid =
        is_hex_exact(out.input_sha256, 64u) &&
        is_hex_exact(out.calibration_sha256, 64u) &&
        is_hex_exact(out.config_sha256, 64u) &&
        is_hex_exact(out.params_sha256, 64u) &&
        is_hex_exact(out.codes_sha256, 64u) &&
        is_hex_exact(out.dequant_sha256, 64u);
    if (out.status == Status::Ok && !hashes_valid) {
        set_parse_failure(out, Status::MalformedSerialization, reason);
        return Status::MalformedSerialization;
    }

    line = next_line();
    if (line == nullptr ||
        !parse_key_values(*line, {"channel_scales"}, vals)) {
        set_parse_failure(out, Status::MalformedSerialization, reason);
        return Status::MalformedSerialization;
    }
    uint32_t channel_count = 0u;
    if (!parse_u32_strict(vals[0], channel_count) ||
        channel_count > kHardMaxCols) {
        set_parse_failure(out, Status::MalformedSerialization, reason);
        return Status::MalformedSerialization;
    }
    out.channel_scales.clear();
    for (uint32_t i = 0u; i < channel_count; ++i) {
        line = next_line();
        if (line == nullptr || line->compare(0u, 14u, "channel_scale=") != 0) {
            set_parse_failure(out, Status::MalformedSerialization, reason);
            return Status::MalformedSerialization;
        }
        const std::string rest = line->substr(14u);
        const size_t colon = rest.find(':');
        if (colon == std::string::npos) {
            set_parse_failure(out, Status::MalformedSerialization, reason);
            return Status::MalformedSerialization;
        }
        uint32_t idx = 0u;
        double value = 0.0;
        if (!parse_u32_strict(rest.substr(0u, colon), idx) ||
            idx != i || !parse_double_strict(rest.substr(colon + 1u), value) ||
            !(value > 0.0)) {
            set_parse_failure(out, Status::MalformedSerialization, reason);
            return Status::MalformedSerialization;
        }
        out.channel_scales.push_back(value);
    }

    line = next_line();
    if (line == nullptr ||
        !parse_key_values(*line, {"diag_importance"}, vals)) {
        set_parse_failure(out, Status::MalformedSerialization, reason);
        return Status::MalformedSerialization;
    }
    uint32_t diag_count = 0u;
    if (!parse_u32_strict(vals[0], diag_count) || diag_count > kHardMaxCols) {
        set_parse_failure(out, Status::MalformedSerialization, reason);
        return Status::MalformedSerialization;
    }
    out.diag_importance.clear();
    for (uint32_t i = 0u; i < diag_count; ++i) {
        line = next_line();
        if (line == nullptr || line->compare(0u, 5u, "diag=") != 0) {
            set_parse_failure(out, Status::MalformedSerialization, reason);
            return Status::MalformedSerialization;
        }
        const std::string rest = line->substr(5u);
        const size_t colon = rest.find(':');
        if (colon == std::string::npos) {
            set_parse_failure(out, Status::MalformedSerialization, reason);
            return Status::MalformedSerialization;
        }
        uint32_t idx = 0u;
        double value = 0.0;
        if (!parse_u32_strict(rest.substr(0u, colon), idx) ||
            idx != i || !parse_double_strict(rest.substr(colon + 1u), value) ||
            value < 0.0) {
            set_parse_failure(out, Status::MalformedSerialization, reason);
            return Status::MalformedSerialization;
        }
        out.diag_importance.push_back(value);
    }

    line = next_line();
    if (line == nullptr ||
        !parse_key_values(*line, {"group_count"}, vals)) {
        set_parse_failure(out, Status::MalformedSerialization, reason);
        return Status::MalformedSerialization;
    }
    uint32_t group_count = 0u;
    if (!parse_u32_strict(vals[0], group_count) ||
        group_count > out.stats.groups) {
        set_parse_failure(out, Status::MalformedSerialization, reason);
        return Status::MalformedSerialization;
    }
    if (group_count != out.stats.groups) {
        set_parse_failure(out, Status::MalformedSerialization, reason);
        return Status::MalformedSerialization;
    }
    out.group_params.clear();
    for (uint32_t gi = 0u; gi < group_count; ++gi) {
        line = next_line();
        if (line == nullptr || line->compare(0u, 6u, "group=") != 0) {
            set_parse_failure(out, Status::MalformedSerialization, reason);
            return Status::MalformedSerialization;
        }
        const std::vector<std::string> fields =
            split_char(line->substr(6u), '|');
        if (fields.size() != 10u) {
            set_parse_failure(out, Status::MalformedSerialization, reason);
            return Status::MalformedSerialization;
        }
        GroupParams gp;
        uint32_t bits = 0u;
        if (!parse_u64_strict(fields[0], gp.element_start) ||
            !parse_u64_strict(fields[1], gp.element_end) ||
            !parse_u32_strict(fields[2], gp.row) ||
            !parse_bool_strict(fields[3], gp.tensor_wide) ||
            !parse_u32_strict(fields[4], bits) || bits > 255u ||
            !scheme_from_name(fields[5], gp.scheme) ||
            !parse_double_strict(fields[6], gp.scale) ||
            !parse_double_strict(fields[7], gp.offset) ||
            !parse_double_strict(fields[8], gp.clip_ratio) ||
            !parse_u32_strict(fields[9], gp.clip_index)) {
            set_parse_failure(out, Status::MalformedSerialization, reason);
            return Status::MalformedSerialization;
        }
        gp.bits = static_cast<uint8_t>(bits);
        if (!(gp.scale > 0.0) || gp.clip_ratio < kMinClipRatio ||
            gp.clip_ratio > 1.0) {
            set_parse_failure(out, Status::MalformedSerialization, reason);
            return Status::MalformedSerialization;
        }
        out.group_params.push_back(gp);
    }
    if (li != lines.size()) {
        set_parse_failure(out, Status::MalformedSerialization, reason);
        return Status::MalformedSerialization;
    }

    if (out.status == Status::Ok) {
        if (out.rows == 0u || out.cols == 0u || out.samples == 0u ||
            out.channel_scales.size() != out.cols ||
            out.diag_importance.size() != out.cols ||
            out.group_params.empty() ||
            out.stats.elements !=
                static_cast<uint64_t>(out.rows) * out.cols ||
            out.stats.groups != out.group_params.size()) {
            set_parse_failure(out, Status::MalformedSerialization, reason);
            return Status::MalformedSerialization;
        }
        for (const GroupParams & gp : out.group_params) {
            if (gp.bits != out.bits || gp.scheme != out.scheme ||
                gp.element_start >= gp.element_end ||
                gp.element_end > out.stats.elements) {
                set_parse_failure(out, Status::MalformedSerialization, reason);
                return Status::MalformedSerialization;
            }
            if (!gp.tensor_wide && gp.row >= out.rows) {
                set_parse_failure(out, Status::MalformedSerialization, reason);
                return Status::MalformedSerialization;
            }
        }
    } else if (!out.channel_scales.empty() || !out.diag_importance.empty() ||
               !out.group_params.empty()) {
        set_parse_failure(out, Status::MalformedSerialization, reason);
        return Status::MalformedSerialization;
    }

    out.checksum = parsed_checksum;
    out.digest = sha_hex;
    return Status::Ok;
}

Status verify_result(const QuantRequest & req, const QuantConfig & cfg,
                     const QuantResult & result,
                     std::string * reason) noexcept {
    QuantResult fresh;
    const Status st = quantize(req, cfg, fresh);
    if (st != Status::Ok) {
        if (result.status == st &&
            canonical_body(result) == canonical_body(fresh) &&
            result.checksum == fresh.checksum &&
            result.digest == fresh.digest) {
            return Status::Ok;
        }
        set_reason(reason, Status::TamperDetected);
        return Status::TamperDetected;
    }
    if (result.status != Status::Ok ||
        result.checksum != fresh.checksum ||
        result.digest != fresh.digest ||
        canonical_body(result) != canonical_body(fresh)) {
        set_reason(reason, Status::TamperDetected);
        return Status::TamperDetected;
    }
    if (!result.codes.empty()) {
        if (result.codes.size() != fresh.codes.size() ||
            compute_codes_hash(result) != result.codes_sha256) {
            set_reason(reason, Status::TamperDetected);
            return Status::TamperDetected;
        }
    }
    if (!result.dequantized.empty()) {
        if (result.dequantized.size() != fresh.dequantized.size() ||
            compute_dequant_hash(result) != result.dequant_sha256) {
            set_reason(reason, Status::TamperDetected);
            return Status::TamperDetected;
        }
    }
    return Status::Ok;
}

std::string receipt_line(const QuantResult & result) {
    char out[512];
    const std::string digest_prefix =
        result.digest.size() >= 16u ? result.digest.substr(0u, 16u)
                                    : result.digest;
    std::snprintf(out, sizeof(out),
                  "wqc-receipt v%u token=%s method=%s scheme=%s bits=%u "
                  "out_err=%.9g weighted_err=%.9g exact_fallback=%s "
                  "exact=%s checksum=%016llx digest=%s",
                  static_cast<unsigned>(result.receipt_version),
                  result.token.c_str(), method_name(result.method),
                  scheme_name(result.scheme),
                  static_cast<unsigned>(result.bits),
                  result.stats.relative_output_error,
                  result.stats.weighted_error,
                  result.used_exact_fallback ? "1" : "0",
                  result.stats.exact_reconstruction ? "1" : "0",
                  static_cast<unsigned long long>(result.checksum),
                  digest_prefix.c_str());
    return std::string(out);
}

} // namespace weight_quant
} // namespace cyber_llama
