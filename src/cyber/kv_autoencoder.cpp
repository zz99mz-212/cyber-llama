#include "cyber_llama/kv_autoencoder.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <numeric>
#include <string>
#include <utility>
#include <vector>

namespace cyber_llama {
namespace kv_autoencoder {

namespace {

static_assert(sizeof(float) == 4, "IEEE-754 f32 required");
static_assert(sizeof(double) == 8, "IEEE-754 f64 required");
static_assert(std::numeric_limits<float>::is_iec559, "IEEE-754 f32 required");
static_assert(std::numeric_limits<double>::is_iec559, "IEEE-754 f64 required");

constexpr double kTinyNorm = 1e-12;
constexpr double kRelQuantEps = 1e-30;
constexpr double kL2Max = 1.0;
constexpr double kLrMax = 1.0;

// -----------------------------------------------------------------------------
// Integer / float little-endian helpers
// -----------------------------------------------------------------------------

bool safe_mul_u64(uint64_t a, uint64_t b, uint64_t & out) noexcept {
    if (a != 0 && b > std::numeric_limits<uint64_t>::max() / a) return false;
    out = a * b;
    return true;
}

bool safe_add_u64(uint64_t a, uint64_t b, uint64_t & out) noexcept {
    if (b > std::numeric_limits<uint64_t>::max() - a) return false;
    out = a + b;
    return true;
}

void put_u16(uint8_t * p, uint16_t v) noexcept {
    p[0] = static_cast<uint8_t>(v & 0xffu);
    p[1] = static_cast<uint8_t>((v >> 8u) & 0xffu);
}

void put_u32(uint8_t * p, uint32_t v) noexcept {
    p[0] = static_cast<uint8_t>(v & 0xffu);
    p[1] = static_cast<uint8_t>((v >> 8u) & 0xffu);
    p[2] = static_cast<uint8_t>((v >> 16u) & 0xffu);
    p[3] = static_cast<uint8_t>((v >> 24u) & 0xffu);
}

void put_u64(uint8_t * p, uint64_t v) noexcept {
    for (unsigned i = 0; i < 8; ++i) {
        p[i] = static_cast<uint8_t>((v >> (8u * i)) & 0xffu);
    }
}

uint16_t get_u16(const uint8_t * p) noexcept {
    return static_cast<uint16_t>(static_cast<uint16_t>(p[0]) |
                                 (static_cast<uint16_t>(p[1]) << 8u));
}

uint32_t get_u32(const uint8_t * p) noexcept {
    return static_cast<uint32_t>(p[0]) |
           (static_cast<uint32_t>(p[1]) << 8u) |
           (static_cast<uint32_t>(p[2]) << 16u) |
           (static_cast<uint32_t>(p[3]) << 24u);
}

uint64_t get_u64(const uint8_t * p) noexcept {
    uint64_t v = 0;
    for (unsigned i = 0; i < 8; ++i) {
        v |= static_cast<uint64_t>(p[i]) << (8u * i);
    }
    return v;
}

void put_f32(uint8_t * p, float v) noexcept {
    uint32_t u = 0;
    std::memcpy(&u, &v, sizeof(u));
    put_u32(p, u);
}

float get_f32(const uint8_t * p) noexcept {
    uint32_t u = get_u32(p);
    float v = 0.0f;
    std::memcpy(&v, &u, sizeof(v));
    return v;
}

void put_f64(uint8_t * p, double v) noexcept {
    uint64_t u = 0;
    std::memcpy(&u, &v, sizeof(u));
    put_u64(p, u);
}

double get_f64(const uint8_t * p) noexcept {
    uint64_t u = get_u64(p);
    double v = 0.0;
    std::memcpy(&v, &u, sizeof(v));
    return v;
}

// -----------------------------------------------------------------------------
// FNV-1a 64 and clean-room FIPS 180-4 SHA-256
// -----------------------------------------------------------------------------

constexpr uint64_t kFnvOffset64 = 0xcbf29ce484222325ULL;
constexpr uint64_t kFnvPrime64  = 1099511628211ULL;

uint64_t fnv_update(uint64_t h, const uint8_t * data, size_t len) noexcept {
    for (size_t i = 0; i < len; ++i) {
        h ^= static_cast<uint64_t>(data[i]);
        h *= kFnvPrime64;
    }
    return h;
}

uint64_t fnv_parts(const uint8_t * a, size_t an,
                   const uint8_t * b, size_t bn) noexcept {
    uint64_t h = fnv_update(kFnvOffset64, a, an);
    return fnv_update(h, b, bn);
}

inline uint32_t rotr32(uint32_t x, uint32_t n) noexcept {
    return (x >> n) | (x << (32u - n));
}

class Sha256 {
public:
    Sha256() { reset(); }

    void reset() noexcept {
        h_[0] = 0x6a09e667u; h_[1] = 0xbb67ae85u;
        h_[2] = 0x3c6ef372u; h_[3] = 0xa54ff53au;
        h_[4] = 0x510e527fu; h_[5] = 0x9b05688cu;
        h_[6] = 0x1f83d9abu; h_[7] = 0x5be0cd19u;
        total_ = 0;
        blen_ = 0;
    }

    void update(const uint8_t * data, size_t len) noexcept {
        if (len == 0) return;
        total_ += static_cast<uint64_t>(len);
        while (len > 0) {
            const size_t take = std::min(len, sizeof(buf_) - blen_);
            std::memcpy(buf_ + blen_, data, take);
            blen_ += take;
            data += take;
            len -= take;
            if (blen_ == sizeof(buf_)) {
                compress(buf_);
                blen_ = 0;
            }
        }
    }

    void finish(uint8_t out[32]) noexcept {
        const uint64_t bits = total_ * 8u;
        uint8_t pad[128];
        size_t pad_len = 0;
        pad[pad_len++] = 0x80u;
        while ((blen_ + pad_len) % 64u != 56u) {
            pad[pad_len++] = 0x00u;
        }
        for (int i = 7; i >= 0; --i) {
            pad[pad_len++] = static_cast<uint8_t>((bits >> (8 * i)) & 0xffu);
        }
        update(pad, pad_len);
        for (int i = 0; i < 8; ++i) {
            out[4 * i + 0] = static_cast<uint8_t>((h_[i] >> 24u) & 0xffu);
            out[4 * i + 1] = static_cast<uint8_t>((h_[i] >> 16u) & 0xffu);
            out[4 * i + 2] = static_cast<uint8_t>((h_[i] >> 8u) & 0xffu);
            out[4 * i + 3] = static_cast<uint8_t>(h_[i] & 0xffu);
        }
    }

private:
    static const uint32_t kK[64];

    void compress(const uint8_t block[64]) noexcept {
        uint32_t w[64];
        for (unsigned i = 0; i < 16; ++i) {
            w[i] = (static_cast<uint32_t>(block[4 * i + 0]) << 24u) |
                   (static_cast<uint32_t>(block[4 * i + 1]) << 16u) |
                   (static_cast<uint32_t>(block[4 * i + 2]) << 8u) |
                   static_cast<uint32_t>(block[4 * i + 3]);
        }
        for (unsigned i = 16; i < 64; ++i) {
            const uint32_t s0 = rotr32(w[i - 15], 7) ^ rotr32(w[i - 15], 18) ^ (w[i - 15] >> 3);
            const uint32_t s1 = rotr32(w[i - 2], 17) ^ rotr32(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = h_[0], b = h_[1], c = h_[2], d = h_[3];
        uint32_t e = h_[4], f = h_[5], g = h_[6], h = h_[7];
        for (unsigned i = 0; i < 64; ++i) {
            const uint32_t S1 = rotr32(e, 6) ^ rotr32(e, 11) ^ rotr32(e, 25);
            const uint32_t ch = (e & f) ^ ((~e) & g);
            const uint32_t temp1 = h + S1 + ch + kK[i] + w[i];
            const uint32_t S0 = rotr32(a, 2) ^ rotr32(a, 13) ^ rotr32(a, 22);
            const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t temp2 = S0 + maj;
            h = g; g = f; f = e; e = d + temp1;
            d = c; c = b; b = a; a = temp1 + temp2;
        }
        h_[0] += a; h_[1] += b; h_[2] += c; h_[3] += d;
        h_[4] += e; h_[5] += f; h_[6] += g; h_[7] += h;
    }

    uint32_t h_[8] = {};
    uint64_t total_ = 0;
    uint8_t  buf_[64] = {};
    size_t   blen_ = 0;
};

const uint32_t Sha256::kK[64] = {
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

void sha256_parts(const uint8_t * a, size_t an,
                  const uint8_t * b, size_t bn,
                  uint8_t out[32]) noexcept {
    Sha256 s;
    s.update(a, an);
    s.update(b, bn);
    s.finish(out);
}

std::string hex32(const uint8_t digest[32]) {
    static const char * hex = "0123456789abcdef";
    std::string s;
    s.reserve(64);
    for (size_t i = 0; i < 32; ++i) {
        s.push_back(hex[(digest[i] >> 4u) & 0x0fu]);
        s.push_back(hex[digest[i] & 0x0fu]);
    }
    return s;
}

// -----------------------------------------------------------------------------
// Layer shape validation
// -----------------------------------------------------------------------------

constexpr uint8_t kActNone = kKvAeActivationNone;
constexpr uint8_t kActTanh = kKvAeActivationTanh;
constexpr uint8_t kActRelu = kKvAeActivationRelu;

struct LayerSpec {
    uint32_t rows = 0;
    uint32_t cols = 0;
    uint8_t  act = kActNone;
};

bool build_layer_specs(KvAeArchitecture arch, uint32_t dim, uint32_t latent,
                       uint32_t hidden, std::vector<LayerSpec> & out) {
    out.clear();
    if (dim == 0 || dim > kKvAeMaxDim) return false;
    if (latent == 0 || latent > dim || latent > kKvAeMaxLatentDim) return false;
    if (hidden > kKvAeMaxHiddenDim) return false;

    uint8_t act = kActNone;
    switch (arch) {
        case KvAeArchitecture::Linear:
            if (hidden != 0) return false;
            break;
        case KvAeArchitecture::Tanh:
            act = kActTanh;
            break;
        case KvAeArchitecture::Relu:
            act = kActRelu;
            break;
        default:
            return false;
    }

    if (arch == KvAeArchitecture::Linear) {
        out.push_back(LayerSpec{latent, dim, kActNone});
        out.push_back(LayerSpec{dim, latent, kActNone});
    } else if (hidden == 0) {
        out.push_back(LayerSpec{latent, dim, act});
        out.push_back(LayerSpec{dim, latent, kActNone});
    } else {
        out.push_back(LayerSpec{hidden, dim, act});
        out.push_back(LayerSpec{latent, hidden, kActNone});
        out.push_back(LayerSpec{hidden, latent, act});
        out.push_back(LayerSpec{dim, hidden, kActNone});
    }
    return true;
}

size_t encoder_layer_count(const KvAeModel & model) {
    return model.hidden_dim > 0 ? 2u : 1u;
}

bool valid_arch_byte(uint8_t b) noexcept {
    return b <= 2u;
}

bool valid_optimizer_byte(uint8_t b) noexcept {
    return b <= 1u;
}

// -----------------------------------------------------------------------------
// Error metrics
// -----------------------------------------------------------------------------

double rel_from_squares(double err_sq, double x_sq) noexcept {
    double denom = std::sqrt(x_sq);
    if (denom < kTinyNorm) denom = kTinyNorm;
    return std::sqrt(err_sq) / denom;
}

struct ErrorMetrics {
    double total_err_sq = 0.0;
    double total_x_sq = 0.0;
    double total_abs = 0.0;
    double max_abs = 0.0;
    double max_block_rel = 0.0;
    uint64_t count = 0;
};

void accumulate_block(ErrorMetrics & m, const float * orig,
                      const float * recon, uint32_t dim) noexcept {
    double block_err = 0.0;
    double block_x = 0.0;
    for (uint32_t j = 0; j < dim; ++j) {
        const double x = static_cast<double>(orig[j]);
        const double d = static_cast<double>(recon[j]) - x;
        const double ad = std::fabs(d);
        block_err += d * d;
        block_x += x * x;
        m.total_abs += ad;
        if (ad > m.max_abs) m.max_abs = ad;
        ++m.count;
    }
    m.total_err_sq += block_err;
    m.total_x_sq += block_x;
    const double block_rel = rel_from_squares(block_err, block_x);
    if (block_rel > m.max_block_rel) m.max_block_rel = block_rel;
}

void accumulate_recon_vec(ErrorMetrics & m, const float * orig,
                          const std::vector<float> & recon, uint32_t dim) noexcept {
    accumulate_block(m, orig, recon.data(), dim);
}

void finalize_metrics(const ErrorMetrics & m, double & rel_frob,
                      double & max_block_rel, double & mae, double & max_abs) noexcept {
    rel_frob = rel_from_squares(m.total_err_sq, m.total_x_sq);
    max_block_rel = m.max_block_rel;
    mae = m.count ? (m.total_abs / static_cast<double>(m.count)) : 0.0;
    max_abs = m.max_abs;
}

double block_rel_error(const float * orig, const std::vector<float> & recon,
                       uint32_t dim) noexcept {
    double err_sq = 0.0;
    double x_sq = 0.0;
    for (uint32_t j = 0; j < dim; ++j) {
        const double x = static_cast<double>(orig[j]);
        const double d = static_cast<double>(recon[j]) - x;
        err_sq += d * d;
        x_sq += x * x;
    }
    return rel_from_squares(err_sq, x_sq);
}

// -----------------------------------------------------------------------------
// Model forward / latent quantization
// -----------------------------------------------------------------------------

double activation_fn(uint8_t act, double z) noexcept {
    if (act == kActTanh) return std::tanh(z);
    if (act == kActRelu) return z > 0.0 ? z : 0.0;
    return z;
}

double activation_deriv(uint8_t act, double z) noexcept {
    if (act == kActTanh) {
        const double a = std::tanh(z);
        return 1.0 - a * a;
    }
    if (act == kActRelu) return z > 0.0 ? 1.0 : 0.0;
    return 1.0;
}

void model_forward_range(const KvAeModel & model,
                         const std::vector<double> & input,
                         size_t start_layer, size_t end_layer,
                         std::vector<double> & current) {
    current = input;
    for (size_t li = start_layer; li < end_layer; ++li) {
        const KvAeLayer & L = model.layers[li];
        std::vector<double> out(L.rows, 0.0);
        for (uint32_t r = 0; r < L.rows; ++r) {
            double sum = static_cast<double>(L.bias_q[r]) *
                         static_cast<double>(L.bias_scale);
            const double sc = static_cast<double>(L.weight_scale[r]);
            if (sc != 0.0) {
                const int8_t * row = L.weight_q.data() +
                                     static_cast<size_t>(r) * L.cols;
                double dot = 0.0;
                for (uint32_t c = 0; c < L.cols; ++c) {
                    dot += static_cast<double>(row[c]) * current[c];
                }
                sum += sc * dot;
            }
            out[r] = activation_fn(L.activation, sum);
        }
        current.swap(out);
    }
}

void model_encode_latent(const KvAeModel & model,
                         const std::vector<double> & x,
                         std::vector<double> & latent) {
    model_forward_range(model, x, 0, encoder_layer_count(model), latent);
}

void model_decode_latent(const KvAeModel & model,
                         const std::vector<double> & latent,
                         std::vector<double> & out) {
    model_forward_range(model, latent, encoder_layer_count(model),
                        model.layers.size(), out);
}

bool model_decode_to_float(const KvAeModel & model,
                           const std::vector<double> & latent,
                           std::vector<float> & out) {
    std::vector<double> dec;
    model_decode_latent(model, latent, dec);
    if (dec.size() != model.dim) return false;
    out.resize(model.dim);
    for (uint32_t j = 0; j < model.dim; ++j) {
        const float v = static_cast<float>(dec[j]);
        if (!std::isfinite(v)) return false;
        out[j] = v;
    }
    return true;
}

double latent_max_q(uint8_t bits) noexcept {
    return bits == 4u ? 7.0 : 127.0;
}

void quantize_latent_vec(const std::vector<double> & latent, uint32_t width,
                         uint8_t bits, std::vector<int> & q,
                         float & scale_out) noexcept {
    const double max_q = latent_max_q(bits);
    double max_abs = 0.0;
    for (uint32_t i = 0; i < width; ++i) {
        const double a = std::fabs(latent[i]);
        if (a > max_abs) max_abs = a;
    }
    float sf = 0.0f;
    if (max_abs > 0.0 && std::isfinite(max_abs)) {
        const double s = max_abs / max_q;
        if (std::isfinite(s) && s > 0.0) {
            sf = static_cast<float>(s);
            if (!(sf > 0.0f) || !std::isfinite(sf)) sf = 0.0f;
        }
    }
    q.assign(width, 0);
    if (sf > 0.0f) {
        const int max_int = static_cast<int>(max_q);
        for (uint32_t i = 0; i < width; ++i) {
            if (!std::isfinite(latent[i])) {
                q[i] = 0;
                continue;
            }
            const double scaled = latent[i] / static_cast<double>(sf);
            long long qi = static_cast<long long>(std::llround(scaled));
            if (qi > max_int) qi = max_int;
            if (qi < -max_int) qi = -max_int;
            q[i] = static_cast<int>(qi);
        }
    }
    scale_out = sf;
}

void dequantize_latent_vec(const std::vector<int> & q, uint32_t width,
                           uint32_t latent_dim, float scale,
                           std::vector<double> & latent) {
    latent.assign(latent_dim, 0.0);
    const double sc = static_cast<double>(scale);
    for (uint32_t i = 0; i < width; ++i) {
        latent[i] = static_cast<double>(q[i]) * sc;
    }
}

void append_codes(std::vector<uint8_t> & out, const std::vector<int> & q,
                  uint8_t bits) {
    if (bits == 8u) {
        for (int v : q) {
            out.push_back(static_cast<uint8_t>(static_cast<uint8_t>(v) & 0xffu));
        }
        return;
    }
    const size_t nbytes = (q.size() + 1u) / 2u;
    const size_t base = out.size();
    out.resize(base + nbytes, 0u);
    for (size_t i = 0; i < q.size(); ++i) {
        const int v = q[i];
        const int nib = v < 0 ? (16 + v) : v;
        if ((i & 1u) == 0u) {
            out[base + i / 2u] = static_cast<uint8_t>(
                static_cast<uint8_t>(out[base + i / 2u]) |
                static_cast<uint8_t>(nib & 0x0f));
        } else {
            out[base + i / 2u] = static_cast<uint8_t>(
                static_cast<uint8_t>(out[base + i / 2u]) |
                static_cast<uint8_t>((nib & 0x0f) << 4));
        }
    }
}

// -----------------------------------------------------------------------------
// Training helpers
// -----------------------------------------------------------------------------

class SplitMix64 {
public:
    explicit SplitMix64(uint64_t seed) : state_(seed) {}

    uint64_t next() noexcept {
        uint64_t z = (state_ += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30u)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27u)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31u);
    }

    double uniform_signed() noexcept {
        const uint64_t r = next() >> 11u;
        const double u = static_cast<double>(r) / 9007199254740992.0;
        return 2.0 * u - 1.0;
    }

private:
    uint64_t state_;
};

struct TrainLayerInfo {
    uint32_t rows = 0;
    uint32_t cols = 0;
    uint8_t  act = kActNone;
    size_t   w_off = 0;
    size_t   b_off = 0;
};

struct TrainNet {
    std::vector<TrainLayerInfo> layers;
    std::vector<double> params;
};

bool build_train_net(const KvAeTrainConfig & cfg, TrainNet & net) {
    std::vector<LayerSpec> specs;
    if (!build_layer_specs(cfg.architecture, cfg.dim, cfg.latent_dim,
                           cfg.hidden_dim, specs)) {
        return false;
    }
    net.layers.clear();
    net.params.clear();
    size_t total = 0;
    for (const LayerSpec & s : specs) {
        const size_t wcount = static_cast<size_t>(s.rows) * s.cols;
        const size_t count = wcount + s.rows;
        if (count > std::numeric_limits<size_t>::max() - total) return false;
        total += count;
    }
    net.params.assign(total, 0.0);

    SplitMix64 rng(cfg.seed ^ 0xa5a5a5a55a5a5a5aULL);
    size_t off = 0;
    for (const LayerSpec & s : specs) {
        TrainLayerInfo ti;
        ti.rows = s.rows;
        ti.cols = s.cols;
        ti.act = s.act;
        ti.w_off = off;
        const size_t wcount = static_cast<size_t>(s.rows) * s.cols;
        off += wcount;
        ti.b_off = off;
        off += s.rows;
        const double fan = static_cast<double>(s.rows) + static_cast<double>(s.cols);
        const double limit = std::sqrt(6.0 / std::max(fan, 1.0));
        for (size_t i = 0; i < wcount; ++i) {
            net.params[ti.w_off + i] = rng.uniform_signed() * limit;
        }
        for (uint32_t i = 0; i < s.rows; ++i) {
            net.params[ti.b_off + i] = 0.0;
        }
        net.layers.push_back(ti);
    }
    return off == total;
}

void forward_train_sample(const TrainNet & net,
                          const float * sample, uint32_t dim,
                          std::vector<std::vector<double>> & acts,
                          std::vector<std::vector<double>> & pre) {
    const size_t L = net.layers.size();
    if (acts.size() != L + 1u) acts.resize(L + 1u);
    if (pre.size() != L) pre.resize(L);
    acts[0].resize(dim);
    for (uint32_t j = 0; j < dim; ++j) acts[0][j] = static_cast<double>(sample[j]);
    for (size_t l = 0; l < L; ++l) {
        const TrainLayerInfo & li = net.layers[l];
        pre[l].resize(li.rows);
        acts[l + 1].resize(li.rows);
        for (uint32_t r = 0; r < li.rows; ++r) {
            double sum = net.params[li.b_off + r];
            const double * wrow = net.params.data() + li.w_off +
                                  static_cast<size_t>(r) * li.cols;
            const double * in = acts[l].data();
            for (uint32_t c = 0; c < li.cols; ++c) {
                sum += wrow[c] * in[c];
            }
            pre[l][r] = sum;
            acts[l + 1][r] = activation_fn(li.act, sum);
        }
    }
}

double eval_train_loss(const TrainNet & net, const float * train,
                       const std::vector<size_t> & idx, uint32_t dim,
                       double l2) {
    const size_t L = net.layers.size();
    const size_t m = idx.size();
    if (L == 0 || L > kKvAeMaxLayers || m == 0 || dim == 0) {
        return std::numeric_limits<double>::infinity();
    }
    std::vector<std::vector<double>> acts(L + 1u), pre(L);
    double loss = 0.0;
    for (size_t i = 0; i < m; ++i) {
        const float * sample = train + idx[i] * static_cast<size_t>(dim);
        forward_train_sample(net, sample, dim, acts, pre);
        double sq = 0.0;
        for (uint32_t j = 0; j < dim; ++j) {
            const double d = acts[L][j] - static_cast<double>(sample[j]);
            sq += d * d;
        }
        loss += sq;
    }
    const double denom = static_cast<double>(m) * static_cast<double>(dim);
    loss = denom > 0.0 ? loss / denom : 0.0;
    if (l2 > 0.0) {
        double pen = 0.0;
        for (const TrainLayerInfo & li : net.layers) {
            const size_t wcount = static_cast<size_t>(li.rows) * li.cols;
            for (size_t i = 0; i < wcount; ++i) {
                const double v = net.params[li.w_off + i];
                pen += v * v;
            }
        }
        loss += 0.5 * l2 * pen;
    }
    return loss;
}

bool compute_gradients(const TrainNet & net, const float * train,
                       const std::vector<size_t> & idx, uint32_t dim,
                       double l2, std::vector<double> & grads,
                       double & loss_out) {
    const size_t L = net.layers.size();
    const size_t m = idx.size();
    if (L == 0 || L > kKvAeMaxLayers || m == 0 || dim == 0) return false;
    grads.assign(net.params.size(), 0.0);
    std::vector<std::vector<double>> acts(L + 1u), pre(L);
    const double denom = static_cast<double>(m) * static_cast<double>(dim);
    if (!(denom > 0.0)) return false;

    double loss = 0.0;
    std::vector<double> delta;
    std::vector<double> delta_prev;

    for (size_t i = 0; i < m; ++i) {
        const float * sample = train + idx[i] * static_cast<size_t>(dim);
        forward_train_sample(net, sample, dim, acts, pre);
        double sq = 0.0;
        for (uint32_t j = 0; j < dim; ++j) {
            const double d = acts[L][j] - static_cast<double>(sample[j]);
            sq += d * d;
        }
        loss += sq / denom;

        delta.resize(dim);
        const double grad_scale = 2.0 / denom;
        for (uint32_t j = 0; j < dim; ++j) {
            delta[j] = grad_scale *
                       (acts[L][j] - static_cast<double>(sample[j]));
        }

        for (size_t l = L; l-- > 0;) {
            const TrainLayerInfo & li = net.layers[l];
            for (uint32_t r = 0; r < li.rows; ++r) {
                const double dr = delta[r];
                grads[li.b_off + r] += dr;
                double * grow = grads.data() + li.w_off +
                                static_cast<size_t>(r) * li.cols;
                const double * a = acts[l].data();
                for (uint32_t c = 0; c < li.cols; ++c) {
                    grow[c] += dr * a[c];
                }
            }
            if (l > 0) {
                const TrainLayerInfo & prev = net.layers[l - 1];
                delta_prev.assign(li.cols, 0.0);
                for (uint32_t r = 0; r < li.rows; ++r) {
                    const double dr = delta[r];
                    if (dr == 0.0) continue;
                    const double * wrow = net.params.data() + li.w_off +
                                          static_cast<size_t>(r) * li.cols;
                    for (uint32_t c = 0; c < li.cols; ++c) {
                        delta_prev[c] += wrow[c] * dr;
                    }
                }
                for (uint32_t c = 0; c < li.cols; ++c) {
                    delta_prev[c] *= activation_deriv(prev.act, pre[l - 1][c]);
                }
                delta.swap(delta_prev);
            }
        }
    }

    if (l2 > 0.0) {
        double pen = 0.0;
        for (const TrainLayerInfo & li : net.layers) {
            const size_t wcount = static_cast<size_t>(li.rows) * li.cols;
            for (size_t i = 0; i < wcount; ++i) {
                const double v = net.params[li.w_off + i];
                pen += v * v;
                grads[li.w_off + i] += l2 * v;
            }
        }
        loss += 0.5 * l2 * pen;
    }

    loss_out = loss;
    return std::isfinite(loss) ? true : false;
}

void apply_latent_permutation(TrainNet & net, const float * train,
                              const std::vector<size_t> & idx, uint32_t dim,
                              uint32_t latent_dim) {
    const size_t L = net.layers.size();
    const size_t enc_count = L == 4u ? 2u : 1u;
    const uint32_t lat = latent_dim;
    const size_t m = idx.size();
    if (m == 0 || enc_count == 0 || enc_count >= L) return;
    std::vector<double> sum(lat, 0.0), sumsq(lat, 0.0);
    for (size_t i = 0; i < m; ++i) {
        const float * sample = train + idx[i] * static_cast<size_t>(dim);
        // Run only the encoder layers.
        std::vector<std::vector<double>> a(enc_count + 1u), z(enc_count);
        a[0].resize(dim);
        for (uint32_t j = 0; j < dim; ++j) a[0][j] = static_cast<double>(sample[j]);
        for (size_t l = 0; l < enc_count; ++l) {
            const TrainLayerInfo & li = net.layers[l];
            z[l].resize(li.rows);
            a[l + 1].resize(li.rows);
            for (uint32_t r = 0; r < li.rows; ++r) {
                double s = net.params[li.b_off + r];
                const double * wrow = net.params.data() + li.w_off +
                                      static_cast<size_t>(r) * li.cols;
                for (uint32_t c = 0; c < li.cols; ++c) s += wrow[c] * a[l][c];
                z[l][r] = s;
                a[l + 1][r] = activation_fn(li.act, s);
            }
        }
        for (uint32_t j = 0; j < lat; ++j) {
            const double v = a[enc_count][j];
            sum[j] += v;
            sumsq[j] += v * v;
        }
    }

    std::vector<uint32_t> perm(lat);
    std::iota(perm.begin(), perm.end(), 0u);
    const double inv_m = m > 0 ? 1.0 / static_cast<double>(m) : 0.0;
    std::vector<double> var(lat, 0.0);
    for (uint32_t j = 0; j < lat; ++j) {
        const double mean = sum[j] * inv_m;
        var[j] = sumsq[j] * inv_m - mean * mean;
        if (var[j] < 0.0) var[j] = 0.0;
    }
    std::sort(perm.begin(), perm.end(), [&](uint32_t a, uint32_t b) {
        if (var[a] != var[b]) return var[a] > var[b];
        return a < b;
    });

    const size_t enc_idx = enc_count - 1u;
    const size_t dec_idx = enc_count;
    const TrainLayerInfo & eli = net.layers[enc_idx];
    const TrainLayerInfo & dli = net.layers[dec_idx];
    // Permute encoder output rows and biases.
    std::vector<double> old_enc(static_cast<size_t>(eli.rows) * eli.cols);
    std::vector<double> old_eb(eli.rows);
    for (size_t i = 0; i < old_enc.size(); ++i) {
        old_enc[i] = net.params[eli.w_off + i];
    }
    for (uint32_t i = 0; i < eli.rows; ++i) old_eb[i] = net.params[eli.b_off + i];
    for (uint32_t i = 0; i < eli.rows; ++i) {
        const uint32_t src = perm[i];
        for (uint32_t c = 0; c < eli.cols; ++c) {
            net.params[eli.w_off + static_cast<size_t>(i) * eli.cols + c] =
                old_enc[static_cast<size_t>(src) * eli.cols + c];
        }
        net.params[eli.b_off + i] = old_eb[src];
    }
    // Permute decoder input columns.
    std::vector<double> old_dec(static_cast<size_t>(dli.rows) * dli.cols);
    for (size_t i = 0; i < old_dec.size(); ++i) {
        old_dec[i] = net.params[dli.w_off + i];
    }
    for (uint32_t r = 0; r < dli.rows; ++r) {
        for (uint32_t c = 0; c < dli.cols; ++c) {
            const uint32_t src = perm[c];
            net.params[dli.w_off + static_cast<size_t>(r) * dli.cols + c] =
                old_dec[static_cast<size_t>(r) * dli.cols + src];
        }
    }
}

bool quantize_row(const double * vals, uint32_t cols,
                  std::vector<int8_t> & out_q, float & scale_out) noexcept {
    double max_abs = 0.0;
    for (uint32_t c = 0; c < cols; ++c) {
        if (!std::isfinite(vals[c])) return false;
        const double a = std::fabs(vals[c]);
        if (a > max_abs) max_abs = a;
    }
    float sf = 0.0f;
    if (max_abs > 0.0) {
        const double s = max_abs / 127.0;
        if (std::isfinite(s) && s > 0.0) {
            sf = static_cast<float>(s);
            if (!(sf > 0.0f) || !std::isfinite(sf)) sf = 0.0f;
        }
    }
    out_q.resize(cols);
    if (sf == 0.0f) {
        for (uint32_t c = 0; c < cols; ++c) out_q[c] = 0;
    } else {
        for (uint32_t c = 0; c < cols; ++c) {
            long long qi = static_cast<long long>(
                std::llround(vals[c] / static_cast<double>(sf)));
            if (qi > 127) qi = 127;
            if (qi < -127) qi = -127;
            out_q[c] = static_cast<int8_t>(qi);
        }
    }
    scale_out = sf;
    return true;
}

bool quantize_net_to_model(const TrainNet & net, const KvAeTrainConfig & cfg,
                           uint32_t samples_used, float initial_loss_f,
                           float final_loss_f, KvAeModel & out) {
    out = KvAeModel{};
    out.architecture = cfg.architecture;
    out.dim = cfg.dim;
    out.latent_dim = cfg.latent_dim;
    out.hidden_dim = cfg.hidden_dim;
    out.train_samples = samples_used;
    out.train_epochs = cfg.epochs;
    out.train_steps = cfg.epochs;
    out.train_optimizer = cfg.optimizer;
    out.train_seed = cfg.seed;
    out.train_initial_loss = initial_loss_f;
    out.train_final_loss = final_loss_f;
    out.layers.resize(net.layers.size());
    for (size_t li = 0; li < net.layers.size(); ++li) {
        const TrainLayerInfo & ti = net.layers[li];
        KvAeLayer & L = out.layers[li];
        L.rows = ti.rows;
        L.cols = ti.cols;
        L.activation = ti.act;
        L.weight_scale.resize(ti.rows);
        L.weight_q.resize(static_cast<size_t>(ti.rows) * ti.cols);
        std::vector<int8_t> qrow;
        for (uint32_t r = 0; r < ti.rows; ++r) {
            const double * w = net.params.data() + ti.w_off +
                               static_cast<size_t>(r) * ti.cols;
            float sc = 0.0f;
            if (!quantize_row(w, ti.cols, qrow, sc)) return false;
            L.weight_scale[r] = sc;
            for (uint32_t c = 0; c < ti.cols; ++c) {
                L.weight_q[static_cast<size_t>(r) * ti.cols + c] = qrow[c];
            }
        }
        const double * b = net.params.data() + ti.b_off;
        std::vector<int8_t> bq;
        float bsc = 0.0f;
        if (!quantize_row(b, ti.rows, bq, bsc)) return false;
        L.bias_q = bq;
        L.bias_scale = bsc;
    }
    return kv_ae_model_valid(out);
}

double eval_model_loss(const KvAeModel & model, const float * train,
                       const std::vector<size_t> & idx, uint32_t dim) {
    const size_t m = idx.size();
    double loss = 0.0;
    std::vector<double> x(dim), latent, dec;
    std::vector<float> recon;
    for (size_t i = 0; i < m; ++i) {
        const float * sample = train + idx[i] * static_cast<size_t>(dim);
        for (uint32_t j = 0; j < dim; ++j) x[j] = static_cast<double>(sample[j]);
        model_encode_latent(model, x, latent);
        model_decode_latent(model, latent, dec);
        for (uint32_t j = 0; j < dim; ++j) {
            const double r = static_cast<double>(static_cast<float>(dec[j]));
            const double d = r - static_cast<double>(sample[j]);
            loss += d * d;
        }
    }
    const double denom = static_cast<double>(m) * static_cast<double>(dim);
    return denom > 0.0 ? loss / denom : 0.0;
}

// -----------------------------------------------------------------------------
// Model streaming helpers
// -----------------------------------------------------------------------------

void write_model_header(uint8_t * hdr, const KvAeModel & model,
                        uint64_t payload_bytes) noexcept {
    std::memset(hdr, 0, kKvAeModelHeaderBytes);
    std::memcpy(hdr, kKvAeModelMagic, 4);
    put_u16(hdr + 4, kKvAeVersion);
    hdr[6] = static_cast<uint8_t>(model.architecture);
    hdr[7] = 0;
    put_u32(hdr + 8, model.dim);
    put_u32(hdr + 12, model.latent_dim);
    put_u32(hdr + 16, model.hidden_dim);
    put_u32(hdr + 20, static_cast<uint32_t>(model.layers.size()));
    put_u64(hdr + 24, payload_bytes);
    put_u32(hdr + 32, model.train_samples);
    put_u32(hdr + 36, model.train_epochs);
    put_u32(hdr + 40, model.train_steps);
    hdr[44] = static_cast<uint8_t>(model.train_optimizer);
    hdr[45] = kKvAeWeightBits;
    put_u64(hdr + 48, model.train_seed);
    put_f32(hdr + 56, model.train_initial_loss);
    put_f32(hdr + 60, model.train_final_loss);
}

void write_wire_header(uint8_t * hdr, const KvAeModel & model,
                       uint32_t num_blocks, const KvAeCodecConfig & cfg,
                       uint32_t min_width, uint32_t max_width,
                       uint64_t model_bytes, uint64_t records_bytes,
                       uint64_t payload_bytes) noexcept {
    uint8_t flags = 0;
    if (cfg.allow_int4) flags |= 0x01u;
    if (cfg.allow_int8) flags |= 0x02u;
    if (cfg.lossless_fallback) flags |= 0x04u;
    std::memset(hdr, 0, kKvAeWireHeaderBytes);
    std::memcpy(hdr, kKvAeWireMagic, 4);
    put_u16(hdr + 4, kKvAeVersion);
    hdr[6] = flags;
    hdr[7] = 0;
    put_u32(hdr + 8, model.dim);
    put_u32(hdr + 12, model.latent_dim);
    put_u32(hdr + 16, num_blocks);
    put_u32(hdr + 20, min_width);
    put_u32(hdr + 24, max_width);
    put_u32(hdr + 28, 0);
    put_u64(hdr + 32, model_bytes);
    put_u64(hdr + 40, records_bytes);
    put_u64(hdr + 48, payload_bytes);
    put_f64(hdr + 56, cfg.max_rel_error);
    put_u64(hdr + 64, cfg.max_bytes_per_block);
}

bool append_record_safe(std::vector<uint8_t> & buf, const uint8_t * data,
                        size_t n, uint64_t & out_size) noexcept {
    if (n > std::numeric_limits<size_t>::max() - buf.size()) return false;
    const size_t ns = buf.size() + n;
    if (static_cast<uint64_t>(ns) > kKvAeMaxWireBytes) return false;
    buf.insert(buf.end(), data, data + n);
    out_size = static_cast<uint64_t>(buf.size());
    return true;
}

// -----------------------------------------------------------------------------
// Control helpers
// -----------------------------------------------------------------------------

void jacobi_eigen_symmetric(const std::vector<double> & a_in, uint32_t n,
                            std::vector<double> & evals,
                            std::vector<double> & evecs) {
    std::vector<double> a = a_in;
    evecs.assign(static_cast<size_t>(n) * n, 0.0);
    for (uint32_t i = 0; i < n; ++i) evecs[static_cast<size_t>(i) * n + i] = 1.0;
    const uint32_t max_sweeps = 64u;
    for (uint32_t sweep = 0; sweep < max_sweeps; ++sweep) {
        double off = 0.0;
        for (uint32_t p = 0; p < n; ++p) {
            for (uint32_t q = p + 1u; q < n; ++q) {
                const double apq = a[static_cast<size_t>(p) * n + q];
                off += apq * apq;
            }
        }
        if (off <= 1e-28) break;
        for (uint32_t p = 0; p < n; ++p) {
            for (uint32_t q = p + 1u; q < n; ++q) {
                const double apq = a[static_cast<size_t>(p) * n + q];
                if (std::fabs(apq) <= 1e-30) continue;
                const double app = a[static_cast<size_t>(p) * n + p];
                const double aqq = a[static_cast<size_t>(q) * n + q];
                const double tau = (aqq - app) / (2.0 * apq);
                const double t = (tau >= 0.0)
                    ? (1.0 / (tau + std::sqrt(1.0 + tau * tau)))
                    : (-1.0 / (-tau + std::sqrt(1.0 + tau * tau)));
                const double c = 1.0 / std::sqrt(1.0 + t * t);
                const double s = t * c;
                for (uint32_t k = 0; k < n; ++k) {
                    if (k == p || k == q) continue;
                    const double akp = a[static_cast<size_t>(k) * n + p];
                    const double akq = a[static_cast<size_t>(k) * n + q];
                    const double np = c * akp - s * akq;
                    const double nq = s * akp + c * akq;
                    a[static_cast<size_t>(k) * n + p] = np;
                    a[static_cast<size_t>(p) * n + k] = np;
                    a[static_cast<size_t>(k) * n + q] = nq;
                    a[static_cast<size_t>(q) * n + k] = nq;
                }
                a[static_cast<size_t>(p) * n + p] = c * c * app - 2.0 * s * c * apq + s * s * aqq;
                a[static_cast<size_t>(q) * n + q] = s * s * app + 2.0 * s * c * apq + c * c * aqq;
                a[static_cast<size_t>(p) * n + q] = 0.0;
                a[static_cast<size_t>(q) * n + p] = 0.0;
                for (uint32_t k = 0; k < n; ++k) {
                    const double vkp = evecs[static_cast<size_t>(k) * n + p];
                    const double vkq = evecs[static_cast<size_t>(k) * n + q];
                    evecs[static_cast<size_t>(k) * n + p] = c * vkp - s * vkq;
                    evecs[static_cast<size_t>(k) * n + q] = s * vkp + c * vkq;
                }
            }
        }
    }
    evals.resize(n);
    for (uint32_t i = 0; i < n; ++i) {
        evals[i] = a[static_cast<size_t>(i) * n + i];
    }
}

bool validate_control_input(const float * data, size_t n_floats, uint32_t dim,
                            bool allow_empty_blocks) {
    if (dim == 0 || dim > kKvAeMaxDim) return false;
    if (n_floats == 0) return allow_empty_blocks ? false : false;
    if (n_floats % dim != 0) return false;
    if (n_floats > kKvAeMaxElements) return false;
    if (data == nullptr) return false;
    for (size_t i = 0; i < n_floats; ++i) {
        if (!std::isfinite(data[i])) return false;
    }
    return true;
}

} // namespace

// -----------------------------------------------------------------------------
// Public status / SHA helpers
// -----------------------------------------------------------------------------

const char * kv_ae_status_reason(KvAeStatus status) noexcept {
    switch (status) {
        case KvAeStatus::Ok:                       return "OK";
        case KvAeStatus::InvalidArgument:          return "NODATA:invalid-argument";
        case KvAeStatus::InvalidConfig:            return "NODATA:invalid-config";
        case KvAeStatus::ShapeMismatch:            return "NODATA:shape-mismatch";
        case KvAeStatus::EmptyInput:               return "NODATA:empty-input";
        case KvAeStatus::NonFiniteInput:           return "NODATA:non-finite-input";
        case KvAeStatus::DegenerateTraining:       return "NODATA:degenerate-training";
        case KvAeStatus::SizeOverflow:             return "RED:size-overflow";
        case KvAeStatus::ErrorBudgetUnsatisfiable: return "RED:error-budget-unsatisfiable";
        case KvAeStatus::MemoryBudgetExceeded:     return "RED:memory-budget-exceeded";
        case KvAeStatus::TruncatedWire:            return "RED:truncated-wire";
        case KvAeStatus::TrailingBytes:            return "RED:trailing-bytes";
        case KvAeStatus::BadMagic:                 return "RED:bad-magic";
        case KvAeStatus::UnsupportedVersion:       return "RED:unsupported-version";
        case KvAeStatus::ChecksumMismatch:         return "RED:checksum-mismatch";
        case KvAeStatus::DigestMismatch:           return "RED:digest-mismatch";
        case KvAeStatus::MalformedPayload:         return "RED:malformed-payload";
        case KvAeStatus::InvalidModel:             return "RED:invalid-model";
        case KvAeStatus::NonFiniteDecoded:         return "RED:non-finite-decoded";
    }
    return "NODATA:unknown-status";
}

void kv_ae_sha256(const uint8_t * data, size_t len, uint8_t out[32]) {
    if (out == nullptr) return;
    Sha256 s;
    if (len > 0 && data != nullptr) s.update(data, len);
    s.finish(out);
}

std::string kv_ae_hex_digest(const uint8_t digest[32]) {
    if (digest == nullptr) return std::string();
    uint8_t tmp[32];
    std::memcpy(tmp, digest, 32);
    return hex32(tmp);
}

// -----------------------------------------------------------------------------
// Model validation / serialization
// -----------------------------------------------------------------------------

bool kv_ae_model_valid(const KvAeModel & model) noexcept {
    if (!valid_arch_byte(static_cast<uint8_t>(model.architecture))) return false;
    if (!valid_optimizer_byte(static_cast<uint8_t>(model.train_optimizer))) return false;
    if (model.dim == 0 || model.dim > kKvAeMaxDim) return false;
    if (model.latent_dim == 0 || model.latent_dim > model.dim ||
        model.latent_dim > kKvAeMaxLatentDim) return false;
    if (model.hidden_dim > kKvAeMaxHiddenDim) return false;
    if (model.train_samples == 0 || model.train_samples > kKvAeMaxTrainSamples) return false;
    if (model.train_epochs == 0 || model.train_epochs > kKvAeMaxEpochs) return false;
    if (model.train_steps == 0 || model.train_steps > kKvAeMaxEpochs) return false;
    if (!std::isfinite(model.train_initial_loss) || model.train_initial_loss < 0.0f) return false;
    if (!std::isfinite(model.train_final_loss) || model.train_final_loss < 0.0f) return false;

    std::vector<LayerSpec> specs;
    if (!build_layer_specs(model.architecture, model.dim, model.latent_dim,
                           model.hidden_dim, specs)) return false;
    if (model.layers.size() != specs.size()) return false;

    for (size_t li = 0; li < specs.size(); ++li) {
        const LayerSpec & sp = specs[li];
        const KvAeLayer & L = model.layers[li];
        if (L.rows != sp.rows || L.cols != sp.cols || L.activation != sp.act) return false;
        const size_t wcount = static_cast<size_t>(L.rows) * L.cols;
        if (L.weight_scale.size() != L.rows) return false;
        if (L.weight_q.size() != wcount) return false;
        if (L.bias_q.size() != L.rows) return false;
        if (!std::isfinite(L.bias_scale) || L.bias_scale < 0.0f) return false;
        bool bias_nonzero_q = false;
        for (int8_t q : model.layers[li].bias_q) {
            if (q < -127) return false;
            if (q != 0) bias_nonzero_q = true;
        }
        if (L.bias_scale == 0.0f && bias_nonzero_q) return false;
        for (uint32_t r = 0; r < L.rows; ++r) {
            const float sc = L.weight_scale[r];
            if (!std::isfinite(sc) || sc < 0.0f) return false;
            bool row_nonzero = false;
            const size_t base = static_cast<size_t>(r) * L.cols;
            for (uint32_t c = 0; c < L.cols; ++c) {
                const int8_t q = L.weight_q[base + c];
                if (q < -127) return false;
                if (q != 0) row_nonzero = true;
            }
            if (sc == 0.0f && row_nonzero) return false;
        }
    }
    return true;
}

KvAeStatus kv_ae_serialize_model(const KvAeModel & model,
                                 std::vector<uint8_t> & wire) {
    wire.clear();
    if (!kv_ae_model_valid(model)) return KvAeStatus::InvalidModel;

    uint64_t payload_bytes = 0;
    for (const KvAeLayer & L : model.layers) {
        uint64_t wcount = 0;
        if (!safe_mul_u64(L.rows, L.cols, wcount)) return KvAeStatus::SizeOverflow;
        uint64_t layer_bytes = 12u;
        uint64_t add = 0;
        if (!safe_mul_u64(L.rows, 4u, add) ||
            !safe_add_u64(layer_bytes, add, layer_bytes) ||
            !safe_add_u64(layer_bytes, wcount, layer_bytes) ||
            !safe_add_u64(layer_bytes, 4u, layer_bytes) ||
            !safe_add_u64(layer_bytes, L.rows, layer_bytes)) {
            return KvAeStatus::SizeOverflow;
        }
        if (!safe_add_u64(payload_bytes, layer_bytes, payload_bytes)) {
            return KvAeStatus::SizeOverflow;
        }
    }
    uint64_t total_bytes = 0;
    if (!safe_add_u64(kKvAeModelHeaderBytes, payload_bytes, total_bytes) ||
        total_bytes > kKvAeMaxWireBytes) {
        return KvAeStatus::SizeOverflow;
    }

    std::vector<uint8_t> payload;
    payload.reserve(static_cast<size_t>(payload_bytes));
    for (const KvAeLayer & L : model.layers) {
        uint8_t tmp[12];
        put_u32(tmp + 0, L.rows);
        put_u32(tmp + 4, L.cols);
        tmp[8] = L.activation;
        tmp[9] = 0; tmp[10] = 0; tmp[11] = 0;
        payload.insert(payload.end(), tmp, tmp + 12);
        uint8_t fbuf[4];
        for (uint32_t r = 0; r < L.rows; ++r) {
            put_f32(fbuf, L.weight_scale[r]);
            payload.insert(payload.end(), fbuf, fbuf + 4);
        }
        const size_t wcount = static_cast<size_t>(L.rows) * L.cols;
        const size_t qbase = payload.size();
        payload.resize(qbase + wcount);
        for (size_t i = 0; i < wcount; ++i) {
            payload[qbase + i] = static_cast<uint8_t>(
                static_cast<uint8_t>(L.weight_q[i]) & 0xffu);
        }
        put_f32(fbuf, L.bias_scale);
        payload.insert(payload.end(), fbuf, fbuf + 4);
        const size_t bbase = payload.size();
        payload.resize(bbase + L.rows);
        for (uint32_t i = 0; i < L.rows; ++i) {
            payload[bbase + i] = static_cast<uint8_t>(
                static_cast<uint8_t>(L.bias_q[i]) & 0xffu);
        }
    }
    if (payload.size() != static_cast<size_t>(payload_bytes)) {
        return KvAeStatus::SizeOverflow;
    }

    wire.assign(kKvAeModelHeaderBytes + payload.size(), 0u);
    uint8_t * hdr = wire.data();
    write_model_header(hdr, model, payload_bytes);
    if (!payload.empty()) {
        std::memcpy(hdr + kKvAeModelHeaderBytes, payload.data(), payload.size());
    }
    const uint64_t checksum = fnv_parts(hdr, kKvAeModelPrefixForChecksum,
                                        payload.data(), payload.size());
    put_u64(hdr + 64, checksum);
    uint8_t digest[32];
    sha256_parts(hdr, kKvAeModelPrefixForSha, payload.data(), payload.size(), digest);
    std::memcpy(hdr + 72, digest, 32);
    return KvAeStatus::Ok;
}

KvAeStatus kv_ae_deserialize_model(const uint8_t * wire, size_t wire_len,
                                   KvAeModel & out) {
    out = KvAeModel{};
    if (wire == nullptr) return wire_len == 0 ? KvAeStatus::TruncatedWire
                                              : KvAeStatus::InvalidArgument;
    if (wire_len < kKvAeModelHeaderBytes) return KvAeStatus::TruncatedWire;
    if (std::memcmp(wire, kKvAeModelMagic, 4) != 0) return KvAeStatus::BadMagic;
    if (get_u16(wire + 4) != kKvAeVersion) return KvAeStatus::UnsupportedVersion;
    const uint8_t arch_b = wire[6];
    if (arch_b > 2u) return KvAeStatus::MalformedPayload;
    if (wire[7] != 0) return KvAeStatus::MalformedPayload;
    if (wire[46] != 0 || wire[47] != 0) return KvAeStatus::MalformedPayload;
    for (size_t i = 104; i < kKvAeModelHeaderBytes; ++i) {
        if (wire[i] != 0) return KvAeStatus::MalformedPayload;
    }

    const uint32_t dim = get_u32(wire + 8);
    const uint32_t latent = get_u32(wire + 12);
    const uint32_t hidden = get_u32(wire + 16);
    const uint32_t num_layers = get_u32(wire + 20);
    const uint64_t payload_bytes = get_u64(wire + 24);
    const uint32_t train_samples = get_u32(wire + 32);
    const uint32_t train_epochs = get_u32(wire + 36);
    const uint32_t train_steps = get_u32(wire + 40);
    const uint8_t optimizer = wire[44];
    const uint8_t weight_bits = wire[45];
    if (!valid_optimizer_byte(optimizer)) return KvAeStatus::MalformedPayload;
    if (weight_bits != kKvAeWeightBits) return KvAeStatus::UnsupportedVersion;

    KvAeArchitecture arch = static_cast<KvAeArchitecture>(arch_b);
    std::vector<LayerSpec> specs;
    if (!build_layer_specs(arch, dim, latent, hidden, specs)) {
        return KvAeStatus::MalformedPayload;
    }
    if (num_layers != specs.size()) return KvAeStatus::MalformedPayload;
    uint64_t total_expected = 0;
    if (!safe_add_u64(kKvAeModelHeaderBytes, payload_bytes, total_expected) ||
        total_expected > kKvAeMaxWireBytes) {
        return KvAeStatus::MalformedPayload;
    }
    if (static_cast<uint64_t>(wire_len) < total_expected) return KvAeStatus::TruncatedWire;
    if (static_cast<uint64_t>(wire_len) > total_expected) return KvAeStatus::TrailingBytes;

    const uint8_t * payload = wire + kKvAeModelHeaderBytes;
    const uint64_t stored_checksum = get_u64(wire + 64);
    const uint64_t calc_checksum = fnv_parts(wire, kKvAeModelPrefixForChecksum,
                                             payload, static_cast<size_t>(payload_bytes));
    if (stored_checksum != calc_checksum) return KvAeStatus::ChecksumMismatch;
    uint8_t digest[32];
    sha256_parts(wire, kKvAeModelPrefixForSha, payload,
                 static_cast<size_t>(payload_bytes), digest);
    if (std::memcmp(digest, wire + 72, 32) != 0) return KvAeStatus::DigestMismatch;

    if (train_samples == 0 || train_samples > kKvAeMaxTrainSamples) return KvAeStatus::MalformedPayload;
    if (train_epochs == 0 || train_epochs > kKvAeMaxEpochs) return KvAeStatus::MalformedPayload;
    if (train_steps == 0 || train_steps > kKvAeMaxEpochs) return KvAeStatus::MalformedPayload;
    const float init_loss = get_f32(wire + 56);
    const float final_loss = get_f32(wire + 60);
    if (!std::isfinite(init_loss) || init_loss < 0.0f) return KvAeStatus::MalformedPayload;
    if (!std::isfinite(final_loss) || final_loss < 0.0f) return KvAeStatus::MalformedPayload;

    KvAeModel model;
    model.architecture = arch;
    model.dim = dim;
    model.latent_dim = latent;
    model.hidden_dim = hidden;
    model.train_samples = train_samples;
    model.train_epochs = train_epochs;
    model.train_steps = train_steps;
    model.train_optimizer = static_cast<KvAeOptimizer>(optimizer);
    model.train_seed = get_u64(wire + 48);
    model.train_initial_loss = init_loss;
    model.train_final_loss = final_loss;
    model.layers.resize(specs.size());

    size_t pos = 0;
    const size_t payload_len = static_cast<size_t>(payload_bytes);
    for (size_t li = 0; li < specs.size(); ++li) {
        if (payload_len - pos < 12u) return KvAeStatus::TruncatedWire;
        const uint32_t rows = get_u32(payload + pos);
        const uint32_t cols = get_u32(payload + pos + 4);
        const uint8_t act = payload[pos + 8];
        if (payload[pos + 9] != 0 || payload[pos + 10] != 0 || payload[pos + 11] != 0) {
            return KvAeStatus::MalformedPayload;
        }
        pos += 12;
        if (rows != specs[li].rows || cols != specs[li].cols || act != specs[li].act) {
            return KvAeStatus::MalformedPayload;
        }
        KvAeLayer & L = model.layers[li];
        L.rows = rows;
        L.cols = cols;
        L.activation = act;
        L.weight_scale.resize(rows);
        const size_t wcount = static_cast<size_t>(rows) * cols;
        const size_t need = static_cast<size_t>(rows) * 4u + wcount + 4u + rows;
        if (payload_len - pos < need) return KvAeStatus::TruncatedWire;
        for (uint32_t r = 0; r < rows; ++r) {
            const float sc = get_f32(payload + pos);
            if (!std::isfinite(sc) || sc < 0.0f) return KvAeStatus::MalformedPayload;
            L.weight_scale[r] = sc;
            pos += 4;
        }
        L.weight_q.resize(wcount);
        for (uint32_t r = 0; r < rows; ++r) {
            bool row_nonzero = false;
            for (uint32_t c = 0; c < cols; ++c) {
                const uint8_t b = payload[pos++];
                if (b == 0x80u) return KvAeStatus::MalformedPayload; // reject -128
                const int v = b >= 128u ? static_cast<int>(b) - 256
                                        : static_cast<int>(b);
                const int8_t q = static_cast<int8_t>(v);
                L.weight_q[static_cast<size_t>(r) * cols + c] = q;
                if (q != 0) row_nonzero = true;
            }
            if (L.weight_scale[r] == 0.0f && row_nonzero) return KvAeStatus::MalformedPayload;
        }
        const float bsc = get_f32(payload + pos);
        if (!std::isfinite(bsc) || bsc < 0.0f) return KvAeStatus::MalformedPayload;
        L.bias_scale = bsc;
        pos += 4;
        L.bias_q.resize(rows);
        bool bias_nonzero = false;
        for (uint32_t r = 0; r < rows; ++r) {
            const uint8_t b = payload[pos++];
            if (b == 0x80u) return KvAeStatus::MalformedPayload;
            const int v = b >= 128u ? static_cast<int>(b) - 256
                                    : static_cast<int>(b);
            const int8_t q = static_cast<int8_t>(v);
            L.bias_q[r] = q;
            if (q != 0) bias_nonzero = true;
        }
        if (bsc == 0.0f && bias_nonzero) return KvAeStatus::MalformedPayload;
    }
    if (pos != payload_len) return KvAeStatus::TrailingBytes;
    if (!kv_ae_model_valid(model)) return KvAeStatus::InvalidModel;
    out = std::move(model);
    return KvAeStatus::Ok;
}

// -----------------------------------------------------------------------------
// Training
// -----------------------------------------------------------------------------

bool kv_ae_train_config_valid(const KvAeTrainConfig & cfg) noexcept {
    if (!valid_arch_byte(static_cast<uint8_t>(cfg.architecture))) return false;
    if (!valid_optimizer_byte(static_cast<uint8_t>(cfg.optimizer))) return false;
    if (cfg.dim == 0 || cfg.dim > kKvAeMaxDim) return false;
    if (cfg.latent_dim == 0 || cfg.latent_dim > cfg.dim ||
        cfg.latent_dim > kKvAeMaxLatentDim) return false;
    if (cfg.hidden_dim > kKvAeMaxHiddenDim) return false;
    if (cfg.architecture == KvAeArchitecture::Linear && cfg.hidden_dim != 0) return false;
    if (cfg.epochs == 0 || cfg.epochs > kKvAeMaxEpochs) return false;
    if (!std::isfinite(cfg.learning_rate) || !(cfg.learning_rate > 0.0) ||
        cfg.learning_rate > kLrMax) return false;
    if (cfg.max_train_blocks == 0 || cfg.max_train_blocks > kKvAeMaxTrainSamples) return false;
    if (!std::isfinite(cfg.l2) || cfg.l2 < 0.0 || cfg.l2 > kL2Max) return false;
    std::vector<LayerSpec> specs;
    return build_layer_specs(cfg.architecture, cfg.dim, cfg.latent_dim,
                             cfg.hidden_dim, specs);
}

KvAeStatus kv_ae_train(const float * train, size_t n_floats,
                       const KvAeTrainConfig & cfg,
                       KvAeModel & out,
                       KvAeTrainStats * stats) {
    out = KvAeModel{};
    auto fail = [&](KvAeStatus st) -> KvAeStatus {
        out = KvAeModel{};
        if (stats != nullptr) {
            *stats = KvAeTrainStats{};
            stats->status = st;
        }
        return st;
    };
    if (!kv_ae_train_config_valid(cfg)) return fail(KvAeStatus::InvalidConfig);
    if (n_floats == 0) return fail(KvAeStatus::EmptyInput);
    if (train == nullptr) return fail(KvAeStatus::InvalidArgument);
    if (n_floats > kKvAeMaxElements) return fail(KvAeStatus::SizeOverflow);
    if ((n_floats % cfg.dim) != 0) return fail(KvAeStatus::ShapeMismatch);
    const size_t total_blocks = n_floats / cfg.dim;
    if (total_blocks == 0) return fail(KvAeStatus::EmptyInput);
    if (total_blocks > std::numeric_limits<uint32_t>::max()) return fail(KvAeStatus::SizeOverflow);
    for (size_t i = 0; i < n_floats; ++i) {
        if (!std::isfinite(train[i])) return fail(KvAeStatus::NonFiniteInput);
    }

    const size_t m = std::min<size_t>(total_blocks, cfg.max_train_blocks);
    std::vector<size_t> idx(m);
    if (m == total_blocks) {
        for (size_t i = 0; i < m; ++i) idx[i] = i;
    } else {
        for (size_t i = 0; i < m; ++i) {
            idx[i] = static_cast<size_t>(
                (static_cast<uint64_t>(i) * static_cast<uint64_t>(total_blocks)) /
                static_cast<uint64_t>(m));
        }
    }

    TrainNet net;
    if (!build_train_net(cfg, net)) return fail(KvAeStatus::DegenerateTraining);
    const double initial_loss = eval_train_loss(net, train, idx, cfg.dim, cfg.l2);
    if (!std::isfinite(initial_loss)) return fail(KvAeStatus::DegenerateTraining);

    const size_t P = net.params.size();
    std::vector<double> grads(P, 0.0), m1(P, 0.0), m2(P, 0.0);
    double pre_quant_loss = initial_loss;
    for (uint32_t epoch = 1; epoch <= cfg.epochs; ++epoch) {
        double loss = 0.0;
        if (!compute_gradients(net, train, idx, cfg.dim, cfg.l2, grads, loss)) {
            return fail(KvAeStatus::DegenerateTraining);
        }
        pre_quant_loss = loss;
        const double lr = cfg.learning_rate;
        if (cfg.optimizer == KvAeOptimizer::Adam) {
            const double b1 = 0.9, b2 = 0.999, eps = 1e-8;
            const double bc1 = 1.0 - std::pow(b1, static_cast<double>(epoch));
            const double bc2 = 1.0 - std::pow(b2, static_cast<double>(epoch));
            for (size_t i = 0; i < P; ++i) {
                const double g = grads[i];
                if (!std::isfinite(g)) return fail(KvAeStatus::DegenerateTraining);
                m1[i] = b1 * m1[i] + (1.0 - b1) * g;
                m2[i] = b2 * m2[i] + (1.0 - b2) * g * g;
                const double mhat = m1[i] / bc1;
                const double vhat = m2[i] / bc2;
                net.params[i] -= lr * mhat / (std::sqrt(vhat) + eps);
                if (!std::isfinite(net.params[i])) return fail(KvAeStatus::DegenerateTraining);
            }
        } else {
            for (size_t i = 0; i < P; ++i) {
                const double g = grads[i];
                if (!std::isfinite(g)) return fail(KvAeStatus::DegenerateTraining);
                net.params[i] -= lr * g;
                if (!std::isfinite(net.params[i])) return fail(KvAeStatus::DegenerateTraining);
            }
        }
    }
    pre_quant_loss = eval_train_loss(net, train, idx, cfg.dim, cfg.l2);
    if (!std::isfinite(pre_quant_loss)) return fail(KvAeStatus::DegenerateTraining);

    apply_latent_permutation(net, train, idx, cfg.dim, cfg.latent_dim);

    KvAeModel model;
    const float init_f = static_cast<float>(initial_loss);
    if (!std::isfinite(init_f)) return fail(KvAeStatus::DegenerateTraining);
    if (!quantize_net_to_model(net, cfg, static_cast<uint32_t>(m), init_f, 0.0f, model)) {
        return fail(KvAeStatus::DegenerateTraining);
    }
    const double final_loss = eval_model_loss(model, train, idx, cfg.dim);
    if (!std::isfinite(final_loss)) return fail(KvAeStatus::DegenerateTraining);
    const float final_f = static_cast<float>(final_loss);
    if (!std::isfinite(final_f)) return fail(KvAeStatus::DegenerateTraining);
    model.train_final_loss = final_f;
    if (!kv_ae_model_valid(model)) return fail(KvAeStatus::DegenerateTraining);

    out = std::move(model);
    if (stats != nullptr) {
        *stats = KvAeTrainStats{};
        stats->dim = cfg.dim;
        stats->latent_dim = cfg.latent_dim;
        stats->hidden_dim = cfg.hidden_dim;
        stats->layers = static_cast<uint32_t>(out.layers.size());
        stats->samples_available = static_cast<uint32_t>(total_blocks);
        stats->samples_used = static_cast<uint32_t>(m);
        stats->epochs = cfg.epochs;
        stats->steps = cfg.epochs;
        stats->optimizer = cfg.optimizer;
        stats->parameter_count = P;
        stats->initial_loss = initial_loss;
        stats->pre_quant_loss = pre_quant_loss;
        stats->final_loss = final_loss;
        stats->status = KvAeStatus::Ok;
    }
    return KvAeStatus::Ok;
}

// -----------------------------------------------------------------------------
// Codec config / encode / decode
// -----------------------------------------------------------------------------

bool kv_ae_codec_config_valid(const KvAeCodecConfig & cfg) noexcept {
    if (!std::isfinite(cfg.max_rel_error) || cfg.max_rel_error < 0.0) return false;
    if (cfg.min_width == 0) return false;
    if (cfg.max_width != 0 && cfg.max_width < cfg.min_width) return false;
    if (!cfg.allow_int4 && !cfg.allow_int8) return false;
    return true;
}

KvAeStatus kv_ae_encode(const KvAeModel & model,
                        const float * blocks, size_t n_floats,
                        const KvAeCodecConfig & cfg,
                        std::vector<uint8_t> & wire,
                        KvAeStats * stats) {
    wire.clear();
    auto fail = [&](KvAeStatus st) -> KvAeStatus {
        wire.clear();
        if (stats != nullptr) {
            *stats = KvAeStats{};
            stats->status = st;
        }
        return st;
    };
    if (blocks == nullptr && n_floats > 0) return fail(KvAeStatus::InvalidArgument);
    if (n_floats == 0) return fail(KvAeStatus::EmptyInput);
    if (!kv_ae_codec_config_valid(cfg)) return fail(KvAeStatus::InvalidConfig);
    if (!kv_ae_model_valid(model)) return fail(KvAeStatus::InvalidModel);
    if (n_floats > kKvAeMaxElements) return fail(KvAeStatus::SizeOverflow);
    if (n_floats % model.dim != 0) return fail(KvAeStatus::ShapeMismatch);
    const size_t num_blocks_sz = n_floats / model.dim;
    if (num_blocks_sz == 0) return fail(KvAeStatus::EmptyInput);
    if (num_blocks_sz > kKvAeMaxBlocks) return fail(KvAeStatus::SizeOverflow);
    const uint32_t num_blocks = static_cast<uint32_t>(num_blocks_sz);
    for (size_t i = 0; i < n_floats; ++i) {
        if (!std::isfinite(blocks[i])) return fail(KvAeStatus::NonFiniteInput);
    }

    const uint32_t min_width = cfg.min_width;
    const uint32_t max_width = cfg.max_width == 0 ? model.latent_dim : cfg.max_width;
    if (min_width > model.latent_dim || max_width > model.latent_dim ||
        min_width > max_width) {
        return fail(KvAeStatus::InvalidConfig);
    }

    std::vector<uint8_t> model_wire;
    KvAeStatus mst = kv_ae_serialize_model(model, model_wire);
    if (mst != KvAeStatus::Ok) return fail(mst);

    uint64_t raw_bytes = 0;
    if (!safe_mul_u64(num_blocks, model.dim, raw_bytes)) return fail(KvAeStatus::SizeOverflow);
    uint64_t raw_bytes_bytes = 0;
    if (!safe_mul_u64(raw_bytes, 4u, raw_bytes_bytes)) return fail(KvAeStatus::SizeOverflow);

    uint64_t max_possible = 0;
    {
        uint64_t per = kKvAeRecordPrefixBytes;
        uint64_t dimf = 0;
        if (!safe_mul_u64(model.dim, 4u, dimf) ||
            !safe_add_u64(per, dimf, per) ||
            !safe_mul_u64(per, num_blocks, max_possible) ||
            !safe_add_u64(max_possible, model_wire.size(), max_possible) ||
            !safe_add_u64(max_possible, kKvAeWireHeaderBytes, max_possible) ||
            max_possible > kKvAeMaxWireBytes) {
            return fail(KvAeStatus::SizeOverflow);
        }
    }

    struct Candidate {
        uint64_t bytes = 0;
        uint32_t width = 0;
        uint8_t bits = 0;
    };
    std::vector<Candidate> cand_list;
    for (uint32_t w = min_width; w <= max_width; ++w) {
        if (cfg.allow_int4) {
            const uint64_t bytes = kKvAeRecordPrefixBytes +
                (static_cast<uint64_t>(w) * 4u + 7u) / 8u;
            if (cfg.max_bytes_per_block == 0 || bytes <= cfg.max_bytes_per_block) {
                cand_list.push_back(Candidate{bytes, w, 4u});
            }
        }
        if (cfg.allow_int8) {
            const uint64_t bytes = kKvAeRecordPrefixBytes +
                (static_cast<uint64_t>(w) * 8u + 7u) / 8u;
            if (cfg.max_bytes_per_block == 0 || bytes <= cfg.max_bytes_per_block) {
                cand_list.push_back(Candidate{bytes, w, 8u});
            }
        }
    }
    std::sort(cand_list.begin(), cand_list.end(),
              [](const Candidate & a, const Candidate & b) {
                  if (a.bytes != b.bytes) return a.bytes < b.bytes;
                  if (a.width != b.width) return a.width < b.width;
                  return a.bits < b.bits;
              });

    std::vector<uint8_t> records;
    records.reserve(static_cast<size_t>(std::min<uint64_t>(max_possible, 1u << 20)));
    ErrorMetrics metrics;
    uint32_t quantized_blocks = 0;
    uint32_t raw_blocks = 0;
    uint32_t ood_fallback_blocks = 0;
    uint32_t int4_blocks = 0;
    uint32_t int8_blocks = 0;
    uint32_t stat_min_width = 0;
    uint32_t stat_max_width = 0;
    uint64_t total_active_width = 0;

    std::vector<double> xd(model.dim), latent, latent_q, dec;
    std::vector<float> recon(model.dim);
    std::vector<int> qvec;
    std::vector<uint8_t> recbuf;

    for (uint32_t bi = 0; bi < num_blocks; ++bi) {
        const float * orig = blocks + static_cast<size_t>(bi) * model.dim;
        for (uint32_t j = 0; j < model.dim; ++j) xd[j] = static_cast<double>(orig[j]);
        model_encode_latent(model, xd, latent);

        bool selected = false;
        Candidate best{};
        std::vector<int> best_q;
        float best_scale = 0.0f;
        std::vector<float> best_recon;
        size_t ci = 0;
        while (ci < cand_list.size()) {
            const uint64_t group_bytes = cand_list[ci].bytes;
            bool group_found = false;
            double group_rel = std::numeric_limits<double>::infinity();
            Candidate group_best{};
            std::vector<int> group_q;
            float group_scale = 0.0f;
            std::vector<float> group_recon;
            while (ci < cand_list.size() && cand_list[ci].bytes == group_bytes) {
                const Candidate & c = cand_list[ci];
                ++ci;
                float sc = 0.0f;
                quantize_latent_vec(latent, c.width, c.bits, qvec, sc);
                dequantize_latent_vec(qvec, c.width, model.latent_dim, sc, latent_q);
                if (!model_decode_to_float(model, latent_q, recon)) continue;
                const double rel = block_rel_error(orig, recon, model.dim);
                if (rel <= cfg.max_rel_error) {
                    if (!group_found || rel < group_rel ||
                        (rel == group_rel &&
                         std::make_pair(c.width, c.bits) <
                         std::make_pair(group_best.width, group_best.bits))) {
                        group_found = true;
                        group_rel = rel;
                        group_best = c;
                        group_q = qvec;
                        group_scale = sc;
                        group_recon = recon;
                    }
                }
            }
            if (group_found) {
                selected = true;
                best = group_best;
                best_q = std::move(group_q);
                best_scale = group_scale;
                best_recon = std::move(group_recon);
                break; // smallest fitting byte size, lowest error in that group
            }
        }

        if (selected) {
            uint64_t rec_len = 0;
            {
                uint64_t code_bytes = (static_cast<uint64_t>(best.width) * best.bits + 7u) / 8u;
                if (!safe_add_u64(kKvAeRecordPrefixBytes, code_bytes, rec_len)) {
                    return fail(KvAeStatus::SizeOverflow);
                }
            }
            recbuf.clear();
            recbuf.resize(kKvAeRecordPrefixBytes, 0u);
            put_f32(recbuf.data(), best_scale);
            recbuf[4] = static_cast<uint8_t>(best.width);
            recbuf[5] = best.bits;
            append_codes(recbuf, best_q, best.bits);
            if (recbuf.size() != rec_len) return fail(KvAeStatus::SizeOverflow);
            uint64_t new_size = 0;
            if (!append_record_safe(records, recbuf.data(), recbuf.size(), new_size) ||
                new_size + model_wire.size() + kKvAeWireHeaderBytes > kKvAeMaxWireBytes) {
                return fail(KvAeStatus::SizeOverflow);
            }
            accumulate_block(metrics, orig, best_recon.data(), model.dim);
            ++quantized_blocks;
            if (best.bits == 4u) ++int4_blocks; else ++int8_blocks;
            if (stat_min_width == 0 || best.width < stat_min_width) stat_min_width = best.width;
            if (best.width > stat_max_width) stat_max_width = best.width;
            total_active_width += best.width;
        } else {
            // No quantized candidate satisfied the error and byte budgets.
            if (!cfg.lossless_fallback) {
                if (cand_list.empty()) return fail(KvAeStatus::MemoryBudgetExceeded);
                return fail(KvAeStatus::ErrorBudgetUnsatisfiable);
            }
            const uint64_t raw_rec_bytes = kKvAeRecordPrefixBytes +
                static_cast<uint64_t>(model.dim) * 4u;
            if (cfg.max_bytes_per_block > 0 && raw_rec_bytes > cfg.max_bytes_per_block) {
                return fail(KvAeStatus::MemoryBudgetExceeded);
            }
            recbuf.assign(static_cast<size_t>(raw_rec_bytes), 0u);
            put_f32(recbuf.data(), 0.0f);
            recbuf[4] = 0u;
            recbuf[5] = 0x80u;
            for (uint32_t j = 0; j < model.dim; ++j) {
                put_f32(recbuf.data() + kKvAeRecordPrefixBytes + 4u * j, orig[j]);
            }
            uint64_t new_size = 0;
            if (!append_record_safe(records, recbuf.data(), recbuf.size(), new_size) ||
                new_size + model_wire.size() + kKvAeWireHeaderBytes > kKvAeMaxWireBytes) {
                return fail(KvAeStatus::SizeOverflow);
            }
            accumulate_block(metrics, orig, orig, model.dim);
            ++raw_blocks;
            ++ood_fallback_blocks;
        }
    }

    uint64_t payload_bytes = 0;
    uint64_t wire_bytes = 0;
    if (!safe_add_u64(model_wire.size(), records.size(), payload_bytes) ||
        !safe_add_u64(kKvAeWireHeaderBytes, payload_bytes, wire_bytes) ||
        wire_bytes > kKvAeMaxWireBytes) {
        return fail(KvAeStatus::SizeOverflow);
    }

    wire.assign(static_cast<size_t>(wire_bytes), 0u);
    uint8_t * hdr = wire.data();
    write_wire_header(hdr, model, num_blocks, cfg, min_width, max_width,
                      model_wire.size(), records.size(), payload_bytes);
    uint8_t * payload = hdr + kKvAeWireHeaderBytes;
    if (!model_wire.empty()) std::memcpy(payload, model_wire.data(), model_wire.size());
    if (!records.empty()) std::memcpy(payload + model_wire.size(), records.data(), records.size());
    const uint64_t checksum = fnv_parts(hdr, kKvAeWirePrefixForChecksum,
                                        payload, static_cast<size_t>(payload_bytes));
    put_u64(hdr + 72, checksum);
    uint8_t digest[32];
    sha256_parts(hdr, kKvAeWirePrefixForSha, payload, static_cast<size_t>(payload_bytes), digest);
    std::memcpy(hdr + 80, digest, 32);

    double rel_frob = 0.0, max_block_rel = 0.0, mae = 0.0, max_abs = 0.0;
    finalize_metrics(metrics, rel_frob, max_block_rel, mae, max_abs);

    if (stats != nullptr) {
        *stats = KvAeStats{};
        stats->dim = model.dim;
        stats->latent_dim = model.latent_dim;
        stats->blocks = num_blocks;
        stats->quantized_blocks = quantized_blocks;
        stats->raw_blocks = raw_blocks;
        stats->ood_fallback_blocks = ood_fallback_blocks;
        stats->int4_blocks = int4_blocks;
        stats->int8_blocks = int8_blocks;
        stats->min_active_width = stat_min_width;
        stats->max_active_width = stat_max_width;
        stats->total_active_width = total_active_width;
        stats->mean_active_width = quantized_blocks
            ? static_cast<double>(total_active_width) / static_cast<double>(quantized_blocks)
            : 0.0;
        stats->raw_bytes = raw_bytes_bytes;
        stats->wire_bytes = wire_bytes;
        stats->header_bytes = kKvAeWireHeaderBytes;
        stats->model_bytes = model_wire.size();
        stats->records_bytes = records.size();
        stats->memory_ratio = raw_bytes_bytes > 0
            ? static_cast<double>(wire_bytes) / static_cast<double>(raw_bytes_bytes)
            : 0.0;
        stats->compression_ratio = wire_bytes > 0
            ? static_cast<double>(raw_bytes_bytes) / static_cast<double>(wire_bytes)
            : 0.0;
        stats->bits_per_element = (num_blocks * model.dim) > 0
            ? static_cast<double>(wire_bytes) * 8.0 /
              (static_cast<double>(num_blocks) * static_cast<double>(model.dim))
            : 0.0;
        stats->rel_frobenius_error = rel_frob;
        stats->max_block_rel_error = max_block_rel;
        stats->mae = mae;
        stats->max_abs_error = max_abs;
        stats->lossless_fallback_used = raw_blocks > 0;
        stats->all_blocks_lossless = raw_blocks == num_blocks;
        stats->status = KvAeStatus::Ok;
    }
    return KvAeStatus::Ok;
}

KvAeStatus kv_ae_decode(const uint8_t * wire, size_t wire_len,
                        std::vector<float> & out,
                        KvAeDecodeStats * stats) {
    out.clear();
    auto fail = [&](KvAeStatus st) -> KvAeStatus {
        out.clear();
        if (stats != nullptr) {
            *stats = KvAeDecodeStats{};
            stats->status = st;
        }
        return st;
    };
    if (wire == nullptr) return wire_len == 0 ? fail(KvAeStatus::TruncatedWire)
                                              : fail(KvAeStatus::InvalidArgument);
    if (wire_len < kKvAeWireHeaderBytes) return fail(KvAeStatus::TruncatedWire);
    if (std::memcmp(wire, kKvAeWireMagic, 4) != 0) return fail(KvAeStatus::BadMagic);
    if (get_u16(wire + 4) != kKvAeVersion) return fail(KvAeStatus::UnsupportedVersion);
    const uint8_t flags = wire[6];
    if ((flags & ~0x07u) != 0u) return fail(KvAeStatus::MalformedPayload);
    if (wire[7] != 0) return fail(KvAeStatus::MalformedPayload);
    if (get_u32(wire + 28) != 0) return fail(KvAeStatus::MalformedPayload);
    for (size_t i = 112; i < kKvAeWireHeaderBytes; ++i) {
        if (wire[i] != 0) return fail(KvAeStatus::MalformedPayload);
    }
    const bool allow_int4 = (flags & 0x01u) != 0;
    const bool allow_int8 = (flags & 0x02u) != 0;
    const bool lossless_fallback = (flags & 0x04u) != 0;
    if (!allow_int4 && !allow_int8) return fail(KvAeStatus::MalformedPayload);

    const uint32_t dim = get_u32(wire + 8);
    const uint32_t latent = get_u32(wire + 12);
    const uint32_t num_blocks = get_u32(wire + 16);
    const uint32_t min_width = get_u32(wire + 20);
    const uint32_t max_width = get_u32(wire + 24);
    const uint64_t model_bytes = get_u64(wire + 32);
    const uint64_t records_bytes = get_u64(wire + 40);
    const uint64_t payload_bytes = get_u64(wire + 48);
    const double max_rel_error = get_f64(wire + 56);
    const uint64_t max_bytes_per_block = get_u64(wire + 64);
    (void)max_bytes_per_block;

    if (dim == 0 || dim > kKvAeMaxDim ||
        latent == 0 || latent > dim || latent > kKvAeMaxLatentDim ||
        num_blocks == 0 || num_blocks > kKvAeMaxBlocks ||
        min_width == 0 || min_width > max_width || max_width > latent) {
        return fail(KvAeStatus::MalformedPayload);
    }
    if (!std::isfinite(max_rel_error) || max_rel_error < 0.0) {
        return fail(KvAeStatus::MalformedPayload);
    }
    uint64_t expect_payload = 0;
    uint64_t expect_wire = 0;
    uint64_t elems = 0;
    if (!safe_mul_u64(num_blocks, dim, elems) || elems > kKvAeMaxElements ||
        !safe_add_u64(model_bytes, records_bytes, expect_payload) ||
        expect_payload != payload_bytes ||
        !safe_add_u64(kKvAeWireHeaderBytes, payload_bytes, expect_wire) ||
        expect_wire > kKvAeMaxWireBytes) {
        return fail(KvAeStatus::MalformedPayload);
    }
    if (static_cast<uint64_t>(wire_len) < expect_wire) return fail(KvAeStatus::TruncatedWire);
    if (static_cast<uint64_t>(wire_len) > expect_wire) return fail(KvAeStatus::TrailingBytes);
    if (model_bytes < kKvAeModelHeaderBytes) return fail(KvAeStatus::MalformedPayload);

    const uint8_t * payload = wire + kKvAeWireHeaderBytes;
    const uint64_t stored_checksum = get_u64(wire + 72);
    const uint64_t calc_checksum = fnv_parts(wire, kKvAeWirePrefixForChecksum,
                                             payload, static_cast<size_t>(payload_bytes));
    if (stored_checksum != calc_checksum) return fail(KvAeStatus::ChecksumMismatch);
    uint8_t digest[32];
    sha256_parts(wire, kKvAeWirePrefixForSha, payload,
                 static_cast<size_t>(payload_bytes), digest);
    if (std::memcmp(digest, wire + 80, 32) != 0) return fail(KvAeStatus::DigestMismatch);

    KvAeModel model;
    KvAeStatus mst = kv_ae_deserialize_model(payload, static_cast<size_t>(model_bytes), model);
    if (mst != KvAeStatus::Ok) return fail(mst);
    if (model.dim != dim || model.latent_dim != latent) return fail(KvAeStatus::MalformedPayload);

    const uint8_t * rec = payload + model_bytes;
    const size_t rec_len = static_cast<size_t>(records_bytes);
    size_t pos = 0;
    out.reserve(static_cast<size_t>(elems));
    uint32_t quantized_blocks = 0;
    uint32_t raw_blocks = 0;
    uint32_t int4_blocks = 0;
    uint32_t int8_blocks = 0;
    uint32_t stat_min_width = 0;
    uint32_t stat_max_width = 0;
    uint64_t total_active_width = 0;
    std::vector<int> qvec;
    std::vector<double> latent_q;
    std::vector<float> recon;

    for (uint32_t bi = 0; bi < num_blocks; ++bi) {
        if (rec_len - pos < kKvAeRecordPrefixBytes) return fail(KvAeStatus::TruncatedWire);
        const float scale = get_f32(rec + pos);
        const uint8_t width = rec[pos + 4];
        const uint8_t bits = rec[pos + 5];
        if (width == 0u && bits == 0x80u) {
            if (!lossless_fallback) return fail(KvAeStatus::MalformedPayload);
            if (get_u32(rec + pos) != 0u) return fail(KvAeStatus::MalformedPayload);
            const size_t need = kKvAeRecordPrefixBytes + static_cast<size_t>(dim) * 4u;
            if (rec_len - pos < need) return fail(KvAeStatus::TruncatedWire);
            pos += kKvAeRecordPrefixBytes;
            for (uint32_t j = 0; j < dim; ++j) {
                const float v = get_f32(rec + pos);
                pos += 4;
                if (!std::isfinite(v)) return fail(KvAeStatus::NonFiniteDecoded);
                out.push_back(v);
            }
            ++raw_blocks;
            continue;
        }
        if (bits != 4u && bits != 8u) return fail(KvAeStatus::MalformedPayload);
        if (width == 0u || width > latent || width < min_width || width > max_width) {
            return fail(KvAeStatus::MalformedPayload);
        }
        if (bits == 4u && !allow_int4) return fail(KvAeStatus::MalformedPayload);
        if (bits == 8u && !allow_int8) return fail(KvAeStatus::MalformedPayload);
        if (!std::isfinite(scale) || scale < 0.0f) return fail(KvAeStatus::MalformedPayload);
        const size_t code_bytes = (static_cast<size_t>(width) * bits + 7u) / 8u;
        if (rec_len - pos < kKvAeRecordPrefixBytes + code_bytes) {
            return fail(KvAeStatus::TruncatedWire);
        }
        pos += kKvAeRecordPrefixBytes;
        qvec.assign(width, 0);
        if (bits == 4u) {
            for (uint32_t i = 0; i < width; ++i) {
                const uint8_t byte = rec[pos + i / 2u];
                const uint8_t nib = (i & 1u) == 0u
                    ? static_cast<uint8_t>(byte & 0x0fu)
                    : static_cast<uint8_t>((byte >> 4u) & 0x0fu);
                if (nib == 0x08u) return fail(KvAeStatus::MalformedPayload);
                const int v = nib >= 8u ? static_cast<int>(nib) - 16
                                        : static_cast<int>(nib);
                if (scale == 0.0f && v != 0) return fail(KvAeStatus::MalformedPayload);
                qvec[i] = v;
            }
            if ((width & 1u) != 0u && code_bytes > 0u) {
                const uint8_t pad = static_cast<uint8_t>((rec[pos + code_bytes - 1u] >> 4u) & 0x0fu);
                if (pad != 0u) return fail(KvAeStatus::MalformedPayload);
            }
        } else {
            for (uint32_t i = 0; i < width; ++i) {
                const uint8_t byte = rec[pos + i];
                if (byte == 0x80u) return fail(KvAeStatus::MalformedPayload);
                const int v = byte >= 128u ? static_cast<int>(byte) - 256
                                           : static_cast<int>(byte);
                if (scale == 0.0f && v != 0) return fail(KvAeStatus::MalformedPayload);
                qvec[i] = v;
            }
        }
        pos += code_bytes;
        dequantize_latent_vec(qvec, width, latent, scale, latent_q);
        if (!model_decode_to_float(model, latent_q, recon)) {
            return fail(KvAeStatus::NonFiniteDecoded);
        }
        for (uint32_t j = 0; j < dim; ++j) out.push_back(recon[j]);
        ++quantized_blocks;
        if (bits == 4u) ++int4_blocks; else ++int8_blocks;
        if (stat_min_width == 0 || width < stat_min_width) stat_min_width = width;
        if (width > stat_max_width) stat_max_width = width;
        total_active_width += width;
    }
    if (pos != rec_len) return fail(KvAeStatus::TrailingBytes);

    const uint64_t raw_bytes = elems * 4u;
    if (stats != nullptr) {
        *stats = KvAeDecodeStats{};
        stats->dim = dim;
        stats->latent_dim = latent;
        stats->blocks = num_blocks;
        stats->quantized_blocks = quantized_blocks;
        stats->raw_blocks = raw_blocks;
        stats->int4_blocks = int4_blocks;
        stats->int8_blocks = int8_blocks;
        stats->min_active_width = stat_min_width;
        stats->max_active_width = stat_max_width;
        stats->total_active_width = total_active_width;
        stats->mean_active_width = quantized_blocks
            ? static_cast<double>(total_active_width) / static_cast<double>(quantized_blocks)
            : 0.0;
        stats->raw_bytes = raw_bytes;
        stats->wire_bytes = static_cast<uint64_t>(wire_len);
        stats->header_bytes = kKvAeWireHeaderBytes;
        stats->model_bytes = model_bytes;
        stats->records_bytes = records_bytes;
        stats->memory_ratio = raw_bytes > 0
            ? static_cast<double>(wire_len) / static_cast<double>(raw_bytes) : 0.0;
        stats->compression_ratio = wire_len > 0
            ? static_cast<double>(raw_bytes) / static_cast<double>(wire_len) : 0.0;
        stats->bits_per_element = elems > 0
            ? static_cast<double>(wire_len) * 8.0 / static_cast<double>(elems) : 0.0;
        stats->status = KvAeStatus::Ok;
    }
    return KvAeStatus::Ok;
}

// -----------------------------------------------------------------------------
// Receipts
// -----------------------------------------------------------------------------

KvAeReceipt kv_ae_receipt(const KvAeModel & model,
                          const std::vector<uint8_t> & wire,
                          const KvAeStats & stats) {
    KvAeReceipt r;
    r.dim = stats.dim;
    r.latent_dim = stats.latent_dim;
    r.architecture = static_cast<uint32_t>(model.architecture);
    r.blocks = stats.blocks;
    r.quantized_blocks = stats.quantized_blocks;
    r.raw_blocks = stats.raw_blocks;
    r.ood_fallback_blocks = stats.ood_fallback_blocks;
    r.raw_bytes = stats.raw_bytes;
    r.wire_bytes = stats.wire_bytes;
    r.model_bytes = stats.model_bytes;
    r.records_bytes = stats.records_bytes;
    r.rel_frobenius_error = stats.rel_frobenius_error;
    r.max_block_rel_error = stats.max_block_rel_error;
    r.mae = stats.mae;
    r.max_abs_error = stats.max_abs_error;
    r.memory_ratio = stats.memory_ratio;
    r.compression_ratio = stats.compression_ratio;
    r.bits_per_element = stats.bits_per_element;
    r.status = stats.status;
    std::vector<uint8_t> model_wire;
    if (kv_ae_serialize_model(model, model_wire) == KvAeStatus::Ok) {
        kv_ae_sha256(model_wire.data(), model_wire.size(), r.model_sha256);
    }
    if (!wire.empty()) {
        kv_ae_sha256(wire.data(), wire.size(), r.wire_sha256);
    } else {
        uint8_t empty[1] = {0};
        kv_ae_sha256(empty, 0, r.wire_sha256);
    }
    return r;
}

std::string kv_ae_receipt_canonical(const KvAeReceipt & r) {
    const std::string model_sha = kv_ae_hex_digest(r.model_sha256);
    const std::string wire_sha = kv_ae_hex_digest(r.wire_sha256);
    const std::string status = kv_ae_status_reason(r.status);
    char buf[2048];
    std::snprintf(buf, sizeof(buf),
        "kvaereceipt;v=1;dim=%u;latent=%u;arch=%u;blocks=%u;"
        "qblocks=%u;rawblocks=%u;ood=%u;raw_bytes=%llu;wire_bytes=%llu;"
        "model_bytes=%llu;records_bytes=%llu;rel_frob=%.9g;max_block=%.9g;"
        "mae=%.9g;max_abs=%.9g;mem_ratio=%.9g;comp_ratio=%.9g;bpe=%.9g;"
        "model_sha256=%s;wire_sha256=%s;status=%s",
        r.dim, r.latent_dim, r.architecture, r.blocks,
        r.quantized_blocks, r.raw_blocks, r.ood_fallback_blocks,
        static_cast<unsigned long long>(r.raw_bytes),
        static_cast<unsigned long long>(r.wire_bytes),
        static_cast<unsigned long long>(r.model_bytes),
        static_cast<unsigned long long>(r.records_bytes),
        r.rel_frobenius_error, r.max_block_rel_error,
        r.mae, r.max_abs_error, r.memory_ratio, r.compression_ratio,
        r.bits_per_element, model_sha.c_str(), wire_sha.c_str(), status.c_str());
    return std::string(buf);
}

bool kv_ae_verify_receipt(const KvAeReceipt & receipt,
                          const std::vector<uint8_t> & wire,
                          const KvAeModel & model) noexcept {
    std::vector<uint8_t> model_wire;
    if (kv_ae_serialize_model(model, model_wire) != KvAeStatus::Ok) return false;
    if (receipt.model_bytes != model_wire.size()) return false;
    if (receipt.wire_bytes != wire.size()) return false;
    if (receipt.dim != model.dim || receipt.latent_dim != model.latent_dim) return false;
    if (receipt.architecture != static_cast<uint32_t>(model.architecture)) return false;
    uint8_t md[32], wd[32];
    kv_ae_sha256(model_wire.data(), model_wire.size(), md);
    if (!wire.empty()) {
        kv_ae_sha256(wire.data(), wire.size(), wd);
    } else {
        uint8_t empty[1] = {0};
        kv_ae_sha256(empty, 0, wd);
    }
    if (std::memcmp(md, receipt.model_sha256, 32) != 0) return false;
    if (std::memcmp(wd, receipt.wire_sha256, 32) != 0) return false;
    return true;
}

// -----------------------------------------------------------------------------
// Controls
// -----------------------------------------------------------------------------

KvAeStatus kv_ae_control_pca(const float * train, size_t n_train,
                             const float * test, size_t n_test,
                             uint32_t dim, uint64_t target_wire_bytes,
                             std::vector<float> & recon,
                             KvAeControlResult * stats) {
    recon.clear();
    auto fail = [&](KvAeStatus st) -> KvAeStatus {
        recon.clear();
        if (stats != nullptr) {
            *stats = KvAeControlResult{};
            stats->target_wire_bytes = target_wire_bytes;
            stats->status = st;
        }
        return st;
    };
    if (!validate_control_input(train, n_train, dim, false) ||
        !validate_control_input(test, n_test, dim, false)) {
        if (dim == 0 || dim > kKvAeMaxDim) return fail(KvAeStatus::InvalidConfig);
        if (n_train == 0 || n_test == 0) return fail(KvAeStatus::EmptyInput);
        if (train == nullptr || test == nullptr) return fail(KvAeStatus::InvalidArgument);
        if (n_train > kKvAeMaxElements || n_test > kKvAeMaxElements) return fail(KvAeStatus::SizeOverflow);
        if ((n_train % dim) != 0 || (n_test % dim) != 0) return fail(KvAeStatus::ShapeMismatch);
        return fail(KvAeStatus::NonFiniteInput);
    }
    const size_t train_blocks = n_train / dim;
    const size_t test_blocks = n_test / dim;
    if (train_blocks == 0 || test_blocks == 0) return fail(KvAeStatus::EmptyInput);
    if (train_blocks > kKvAeMaxBlocks || test_blocks > kKvAeMaxBlocks) return fail(KvAeStatus::SizeOverflow);
    if (target_wire_bytes < kKvAeWireHeaderBytes) return fail(KvAeStatus::MemoryBudgetExceeded);

    // Mean and covariance of the training rows.
    std::vector<double> mean(dim, 0.0);
    for (size_t b = 0; b < train_blocks; ++b) {
        const float * row = train + b * dim;
        for (uint32_t j = 0; j < dim; ++j) mean[j] += static_cast<double>(row[j]);
    }
    for (uint32_t j = 0; j < dim; ++j) mean[j] /= static_cast<double>(train_blocks);
    std::vector<double> cov(static_cast<size_t>(dim) * dim, 0.0);
    std::vector<double> centered(dim, 0.0);
    for (size_t b = 0; b < train_blocks; ++b) {
        const float * row = train + b * dim;
        for (uint32_t j = 0; j < dim; ++j) centered[j] = static_cast<double>(row[j]) - mean[j];
        for (uint32_t i = 0; i < dim; ++i) {
            const double ci = centered[i];
            for (uint32_t j = 0; j < dim; ++j) {
                cov[static_cast<size_t>(i) * dim + j] += ci * centered[j];
            }
        }
    }
    const double inv_n = 1.0 / static_cast<double>(train_blocks);
    for (double & v : cov) v *= inv_n;

    std::vector<double> evals, evecs;
    jacobi_eigen_symmetric(cov, dim, evals, evecs);
    std::vector<uint32_t> order(dim);
    std::iota(order.begin(), order.end(), 0u);
    std::sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) {
        if (evals[a] != evals[b]) return evals[a] > evals[b];
        return a < b;
    });

    // Quantize the mean (one symmetric int8 scale).
    std::vector<int8_t> mean_q;
    float mean_scale = 0.0f;
    if (!quantize_row(mean.data(), dim, mean_q, mean_scale)) return fail(KvAeStatus::DegenerateTraining);
    std::vector<double> mean_deq(dim, 0.0);
    for (uint32_t j = 0; j < dim; ++j) {
        mean_deq[j] = static_cast<double>(mean_q[j]) * static_cast<double>(mean_scale);
    }

    // Precompute quantized basis rows for every rank prefix.
    struct BasisRow {
        std::vector<int8_t> q;
        float scale = 0.0f;
        std::vector<double> deq;
    };
    std::vector<BasisRow> basis(dim);
    std::vector<double> vec(dim, 0.0);
    for (uint32_t k = 0; k < dim; ++k) {
        const uint32_t eidx = order[k];
        for (uint32_t j = 0; j < dim; ++j) {
            vec[j] = evecs[static_cast<size_t>(j) * dim + eidx];
        }
        BasisRow & br = basis[k];
        if (!quantize_row(vec.data(), dim, br.q, br.scale)) {
            return fail(KvAeStatus::DegenerateTraining);
        }
        br.deq.resize(dim);
        for (uint32_t j = 0; j < dim; ++j) {
            br.deq[j] = static_cast<double>(br.q[j]) * static_cast<double>(br.scale);
        }
    }

    const uint64_t header_bytes = kKvAeWireHeaderBytes;
    bool found = false;
    double best_rel = 0.0;
    KvAeControlResult best_result;
    std::vector<float> best_recon;
    std::vector<float> cand_recon(static_cast<size_t>(test_blocks) * dim);

    for (uint32_t rank = 1; rank <= dim; ++rank) {
        const uint64_t model_bytes = 32u +
            static_cast<uint64_t>(dim) + 4u +
            static_cast<uint64_t>(rank) * (static_cast<uint64_t>(dim) + 4u);
        const uint8_t bit_opts[2] = {4u, 8u};
        for (uint8_t bits : bit_opts) {
            const uint64_t code_bytes_per_block = 4u +
                (static_cast<uint64_t>(rank) * bits + 7u) / 8u;
            const uint64_t records_bytes = static_cast<uint64_t>(test_blocks) * code_bytes_per_block;
            uint64_t total = 0;
            if (!safe_add_u64(header_bytes, model_bytes, total) ||
                !safe_add_u64(total, records_bytes, total)) {
                continue;
            }
            if (total > target_wire_bytes) continue;

            ErrorMetrics m;
            for (size_t b = 0; b < test_blocks; ++b) {
                const float * row = test + b * dim;
                std::vector<double> lat(rank, 0.0);
                for (uint32_t k = 0; k < rank; ++k) {
                    double dot = 0.0;
                    for (uint32_t j = 0; j < dim; ++j) {
                        dot += basis[k].deq[j] *
                               (static_cast<double>(row[j]) - mean_deq[j]);
                    }
                    lat[k] = dot;
                }
                std::vector<int> lq;
                float lscale = 0.0f;
                quantize_latent_vec(lat, rank, bits, lq, lscale);
                std::vector<double> latq(rank, 0.0);
                for (uint32_t k = 0; k < rank; ++k) {
                    latq[k] = static_cast<double>(lq[k]) * static_cast<double>(lscale);
                }
                std::vector<float> outrow(dim, 0.0f);
                for (uint32_t j = 0; j < dim; ++j) {
                    double val = mean_deq[j];
                    for (uint32_t k = 0; k < rank; ++k) val += latq[k] * basis[k].deq[j];
                    outrow[j] = static_cast<float>(val);
                }
                for (uint32_t j = 0; j < dim; ++j) {
                    cand_recon[b * dim + j] = outrow[j];
                }
                accumulate_recon_vec(m, row, outrow, dim);
            }
            double rel = 0.0, maxb = 0.0, mae = 0.0, maxa = 0.0;
            finalize_metrics(m, rel, maxb, mae, maxa);
            const bool better = !found || rel < best_rel ||
                (rel == best_rel && total < best_result.wire_bytes) ||
                (rel == best_rel && total == best_result.wire_bytes &&
                 std::make_pair(rank, bits) <
                 std::make_pair(best_result.rank, best_result.latent_bits));
            if (better) {
                found = true;
                best_rel = rel;
                best_recon = cand_recon;
                best_result = KvAeControlResult{};
                best_result.rel_frobenius_error = rel;
                best_result.max_block_rel_error = maxb;
                best_result.mae = mae;
                best_result.max_abs_error = maxa;
                best_result.target_wire_bytes = target_wire_bytes;
                best_result.wire_bytes = total;
                best_result.header_bytes = header_bytes;
                best_result.model_bytes = model_bytes;
                best_result.records_bytes = records_bytes;
                best_result.code_bytes = records_bytes -
                    static_cast<uint64_t>(test_blocks) * 4u;
                best_result.unused_bytes = target_wire_bytes - total;
                best_result.rank = rank;
                best_result.latent_bits = bits;
                best_result.bits_per_element = static_cast<double>(total) * 8.0 /
                    (static_cast<double>(test_blocks) * static_cast<double>(dim));
                best_result.status = KvAeStatus::Ok;
            }
        }
    }
    if (!found) return fail(KvAeStatus::MemoryBudgetExceeded);
    recon = std::move(best_recon);
    if (stats != nullptr) *stats = best_result;
    return KvAeStatus::Ok;
}

KvAeStatus kv_ae_control_quant(const float * test, size_t n_test,
                               uint32_t dim, uint64_t target_wire_bytes,
                               std::vector<float> & recon,
                               KvAeControlResult * stats) {
    recon.clear();
    auto fail = [&](KvAeStatus st) -> KvAeStatus {
        recon.clear();
        if (stats != nullptr) {
            *stats = KvAeControlResult{};
            stats->target_wire_bytes = target_wire_bytes;
            stats->status = st;
        }
        return st;
    };
    if (!validate_control_input(test, n_test, dim, false)) {
        if (dim == 0 || dim > kKvAeMaxDim) return fail(KvAeStatus::InvalidConfig);
        if (n_test == 0) return fail(KvAeStatus::EmptyInput);
        if (test == nullptr) return fail(KvAeStatus::InvalidArgument);
        if (n_test > kKvAeMaxElements) return fail(KvAeStatus::SizeOverflow);
        if ((n_test % dim) != 0) return fail(KvAeStatus::ShapeMismatch);
        return fail(KvAeStatus::NonFiniteInput);
    }
    const size_t blocks = n_test / dim;
    if (blocks == 0) return fail(KvAeStatus::EmptyInput);
    if (blocks > kKvAeMaxBlocks) return fail(KvAeStatus::SizeOverflow);
    if (target_wire_bytes < kKvAeWireHeaderBytes) return fail(KvAeStatus::MemoryBudgetExceeded);

    const uint64_t header_bytes = kKvAeWireHeaderBytes;
    bool found = false;
    double best_rel = 0.0;
    KvAeControlResult best_result;
    std::vector<float> best_recon;
    std::vector<float> cand_recon(blocks * dim);

    for (uint32_t bits = 2; bits <= 8; ++bits) {
        const uint64_t code_bytes_per_block = 4u +
            (static_cast<uint64_t>(dim) * bits + 7u) / 8u;
        uint64_t records_bytes = 0;
        if (!safe_mul_u64(blocks, code_bytes_per_block, records_bytes)) continue;
        uint64_t total = 0;
        if (!safe_add_u64(header_bytes, records_bytes, total)) continue;
        if (total > target_wire_bytes) continue;

        const int levels = (1 << (bits - 1u)) - 1;
        ErrorMetrics m;
        for (size_t b = 0; b < blocks; ++b) {
            const float * row = test + b * dim;
            double max_abs = 0.0;
            for (uint32_t j = 0; j < dim; ++j) {
                const double a = std::fabs(static_cast<double>(row[j]));
                if (a > max_abs) max_abs = a;
            }
            float sf = 0.0f;
            if (max_abs > 0.0 && std::isfinite(max_abs)) {
                const double s = max_abs / static_cast<double>(levels);
                if (std::isfinite(s) && s > 0.0) {
                    sf = static_cast<float>(s);
                    if (!(sf > 0.0f) || !std::isfinite(sf)) sf = 0.0f;
                }
            }
            std::vector<float> outrow(dim, 0.0f);
            for (uint32_t j = 0; j < dim; ++j) {
                int q = 0;
                if (sf > 0.0f) {
                    long long qi = static_cast<long long>(
                        std::llround(static_cast<double>(row[j]) /
                                     static_cast<double>(sf)));
                    if (qi > levels) qi = levels;
                    if (qi < -levels) qi = -levels;
                    q = static_cast<int>(qi);
                }
                outrow[j] = static_cast<float>(
                    static_cast<double>(q) * static_cast<double>(sf));
                cand_recon[b * dim + j] = outrow[j];
            }
            accumulate_recon_vec(m, row, outrow, dim);
        }
        double rel = 0.0, maxb = 0.0, mae = 0.0, maxa = 0.0;
        finalize_metrics(m, rel, maxb, mae, maxa);
        const bool better = !found || rel < best_rel ||
            (rel == best_rel && total < best_result.wire_bytes);
        if (better) {
            found = true;
            best_rel = rel;
            best_recon = cand_recon;
            best_result = KvAeControlResult{};
            best_result.rel_frobenius_error = rel;
            best_result.max_block_rel_error = maxb;
            best_result.mae = mae;
            best_result.max_abs_error = maxa;
            best_result.target_wire_bytes = target_wire_bytes;
            best_result.wire_bytes = total;
            best_result.header_bytes = header_bytes;
            best_result.model_bytes = 0;
            best_result.records_bytes = records_bytes;
            best_result.code_bytes = records_bytes -
                static_cast<uint64_t>(blocks) * 4u;
            best_result.unused_bytes = target_wire_bytes - total;
            best_result.rank = bits;
            best_result.latent_bits = static_cast<uint8_t>(bits);
            best_result.bits_per_element = static_cast<double>(total) * 8.0 /
                (static_cast<double>(blocks) * static_cast<double>(dim));
            best_result.status = KvAeStatus::Ok;
        }
    }
    if (!found) return fail(KvAeStatus::MemoryBudgetExceeded);
    recon = std::move(best_recon);
    if (stats != nullptr) *stats = best_result;
    return KvAeStatus::Ok;
}

} // namespace kv_autoencoder
} // namespace cyber_llama
