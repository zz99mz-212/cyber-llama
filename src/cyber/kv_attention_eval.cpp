// SPDX-License-Identifier: MIT
// Provenance-Declaration: cyber-llama fork addition (commit 128a487c7, module kv_attention_eval; rights MIT-llama-fork; base LICENSE MIT, NOTICE.cyber.md).
// Origin: standard-engineering (deterministic attention-output evaluation harness over standard metrics).
// Clean-room: authored for cyber-llama from published algorithms, standard mathematics, public specifications and concept-level design notes; no third-party or sibling-repository code copied (NOTICE.cyber.md section 2).
// Provenance note: author declaration observed on disk; not an independent legal attestation.
// R240 clean-room deterministic full attention-output evaluation harness for
// KV compression. Classical scalar CPU, C++17 standard library only.

#include "cyber_llama/kv_attention_eval.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <initializer_list>
#include <limits>
#include <numeric>
#include <set>
#include <utility>

namespace cyber_llama {
namespace kvae {

const char * execution_class() noexcept { return "classical-cpu-deterministic"; }

const char * scope_note() noexcept {
    return "full-attention-output-kv-eval:synthetic-and-optional-observed-capture:"
           "no-live-model-quality-claim:classical-cpu-no-quantum";
}

const char * module_version() noexcept { return "R240-kvae-1"; }

// -----------------------------------------------------------------------------
// Status
// -----------------------------------------------------------------------------

std::string Status::token() const {
    switch (code) {
        case StatusCode::Ok:
            return "OBSERVED";
        case StatusCode::NoData:
            return "NODATA:" + reason;
        case StatusCode::Rejected:
            return "RED:" + reason;
    }
    return "RED:unknown-status";
}

Status make_ok() { return Status{StatusCode::Ok, ""}; }
Status make_nodata(const std::string & reason) {
    return Status{StatusCode::NoData, reason};
}
Status make_rejected(const std::string & reason) {
    return Status{StatusCode::Rejected, reason};
}

const char * status_code_name(StatusCode code) noexcept {
    switch (code) {
        case StatusCode::Ok:
            return "OK";
        case StatusCode::NoData:
            return "NODATA";
        case StatusCode::Rejected:
            return "RED";
    }
    return "UNKNOWN";
}

// -----------------------------------------------------------------------------
// Internal helpers
// -----------------------------------------------------------------------------

namespace {

inline uint32_t rotr32(uint32_t x, uint32_t n) {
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
        0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u};

    uint32_t w[64];
    for (int i = 0; i < 16; ++i) {
        w[i] = (uint32_t(block[4 * i]) << 24) |
               (uint32_t(block[4 * i + 1]) << 16) |
               (uint32_t(block[4 * i + 2]) << 8) |
               uint32_t(block[4 * i + 3]);
    }
    for (int i = 16; i < 64; ++i) {
        const uint32_t s0 =
            rotr32(w[i - 15], 7) ^ rotr32(w[i - 15], 18) ^ (w[i - 15] >> 3);
        const uint32_t s1 =
            rotr32(w[i - 2], 17) ^ rotr32(w[i - 2], 19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }

    uint32_t a = h[0], b = h[1], c = h[2], d = h[3];
    uint32_t e = h[4], f = h[5], g = h[6], hh = h[7];
    for (int i = 0; i < 64; ++i) {
        const uint32_t s1 = rotr32(e, 6) ^ rotr32(e, 11) ^ rotr32(e, 25);
        const uint32_t ch = (e & f) ^ ((~e) & g);
        const uint32_t t1 = hh + s1 + ch + k[i] + w[i];
        const uint32_t s0 = rotr32(a, 2) ^ rotr32(a, 13) ^ rotr32(a, 22);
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

std::string sha256_hex_impl(const void * data, size_t len) {
    const uint8_t * bytes = static_cast<const uint8_t *>(data);
    uint32_t h[8] = {0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
                    0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u};
    size_t i = 0;
    for (; i + 64 <= len; i += 64) {
        sha256_compress(h, bytes + i);
    }
    uint8_t tail[128] = {};
    const size_t rem = len - i;
    if (rem > 0) {
        std::memcpy(tail, bytes + i, rem);
    }
    tail[rem] = 0x80u;
    const size_t tail_len = (rem < 56) ? 64u : 128u;
    const uint64_t bits = uint64_t(len) * 8u;
    for (int j = 0; j < 8; ++j) {
        tail[tail_len - 1 - size_t(j)] = uint8_t((bits >> (8 * j)) & 0xffu);
    }
    sha256_compress(h, tail);
    if (tail_len == 128) {
        sha256_compress(h, tail + 64);
    }
    static const char * hex = "0123456789abcdef";
    std::string out;
    out.resize(64);
    for (int j = 0; j < 8; ++j) {
        for (int b = 0; b < 4; ++b) {
            const uint8_t byte = uint8_t((h[j] >> (24 - 8 * b)) & 0xffu);
            out[size_t(j * 4 + b) * 2] = hex[(byte >> 4) & 0xfu];
            out[size_t(j * 4 + b) * 2 + 1] = hex[byte & 0xfu];
        }
    }
    return out;
}

std::string json_escape(const std::string & in) {
    std::string out;
    out.reserve(in.size() + 8);
    for (unsigned char ch : in) {
        switch (ch) {
            case '"':
                out += "\\\"";
                break;
            case '\\':
                out += "\\\\";
                break;
            case '\n':
                out += "\\n";
                break;
            case '\r':
                out += "\\r";
                break;
            case '\t':
                out += "\\t";
                break;
            default:
                if (ch < 0x20u) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x",
                                  static_cast<unsigned>(ch));
                    out += buf;
                } else {
                    out.push_back(static_cast<char>(ch));
                }
                break;
        }
    }
    return out;
}

std::string json_string(const std::string & s) {
    return "\"" + json_escape(s) + "\"";
}

std::string json_bool(bool b) { return b ? "true" : "false"; }

std::string fmt_double(double x) {
    if (!std::isfinite(x)) {
        return "null";
    }
    if (x == 0.0) {
        x = 0.0; // normalise negative zero
    }
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%.17g", x);
    // %g follows the process locale for the decimal separator; canonical JSON
    // must not. Normalise any comma to a dot (no other locale-dependent
    // formatting is requested).
    std::string out(buf);
    for (char & c : out) {
        if (c == ',') {
            c = '.';
        }
    }
    return out;
}

struct SplitMix64 {
    uint64_t state;
    explicit SplitMix64(uint64_t seed) : state(seed) {}
    uint64_t next() {
        uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }
    double unit() {
        return double(next() >> 11) * (1.0 / 9007199254740992.0);
    }
    double signed_unit() { return 2.0 * unit() - 1.0; }
};

uint64_t mix_seed(uint64_t seed, uint64_t a, uint64_t b, uint64_t c) {
    SplitMix64 r(seed ^ (a * 0x9e3779b97f4a7c15ULL) ^ (b * 0xbf58476d1ce4e5b9ULL) ^
                 (c * 0x94d049bb133111ebULL));
    return r.next();
}

uint16_t float_to_half(float f) {
    uint32_t x = 0;
    std::memcpy(&x, &f, sizeof(x));
    const uint32_t sign = (x >> 16) & 0x8000u;
    const uint32_t exp = (x >> 23) & 0xffu;
    const uint32_t mant = x & 0x7fffffu;
    if (exp == 0xffu) {
        if (mant == 0) {
            return uint16_t(sign | 0x7c00u);
        }
        uint32_t payload = mant >> 13;
        if (payload == 0) {
            payload = 1;
        }
        return uint16_t(sign | 0x7c00u | payload | 0x0200u);
    }
    int32_t he = int32_t(exp) - 127 + 15;
    if (he >= 31) {
        return uint16_t(sign | 0x7c00u);
    }
    if (he <= 0) {
        if (he < -10) {
            return uint16_t(sign);
        }
        const uint32_t m = mant | 0x800000u;
        const uint32_t shift = uint32_t(14 - he);
        uint32_t q = m >> shift;
        const uint32_t rem = m & ((1u << shift) - 1u);
        const uint32_t halfway = 1u << (shift - 1u);
        if (rem > halfway || (rem == halfway && (q & 1u))) {
            ++q;
        }
        if (q >= 0x400u) {
            return uint16_t(sign | 0x0400u);
        }
        return uint16_t(sign | q);
    }
    uint32_t hm = mant >> 13;
    const uint32_t rem = mant & 0x1fffu;
    if (rem > 0x1000u || (rem == 0x1000u && (hm & 1u))) {
        ++hm;
        if (hm == 0x400u) {
            hm = 0;
            ++he;
            if (he >= 31) {
                return uint16_t(sign | 0x7c00u);
            }
        }
    }
    return uint16_t(sign | (uint32_t(he) << 10) | hm);
}

float half_to_float(uint16_t h) {
    const uint32_t sign = uint32_t(h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1fu;
    uint32_t mant = h & 0x3ffu;
    uint32_t x = 0;
    if (exp == 0) {
        if (mant == 0) {
            x = sign;
        } else {
            int32_t e = -14;
            while ((mant & 0x400u) == 0) {
                mant <<= 1;
                --e;
            }
            mant &= 0x3ffu;
            x = sign | (uint32_t(e + 127) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        x = sign | 0x7f800000u | (mant << 13);
    } else {
        x = sign | ((exp - 15 + 127) << 23) | (mant << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &x, sizeof(f));
    return f;
}

bool is_power_of_two(size_t n) { return n != 0 && (n & (n - 1)) == 0; }

// In-place orthonormal Walsh-Hadamard transform; n must be a power of two.
void fwht(std::vector<double> & v) {
    const size_t n = v.size();
    for (size_t len = 1; len < n; len <<= 1) {
        for (size_t i = 0; i < n; i += 2 * len) {
            for (size_t j = 0; j < len; ++j) {
                const double a = v[i + j];
                const double b = v[i + j + len];
                v[i + j] = a + b;
                v[i + j + len] = a - b;
            }
        }
    }
    const double s = 1.0 / std::sqrt(double(n));
    for (double & x : v) {
        x *= s;
    }
}

bool checked_product(std::initializer_list<size_t> factors, size_t & out) {
    size_t p = 1;
    for (size_t f : factors) {
        if (f != 0 && p > std::numeric_limits<size_t>::max() / f) {
            return false;
        }
        p *= f;
    }
    out = p;
    return true;
}

double entropy_nats(const std::vector<double> & p) {
    double h = 0.0;
    for (double x : p) {
        if (x > 0.0) {
            h -= x * std::log(x);
        }
    }
    return h;
}

double kl_nats(const std::vector<double> & p, const std::vector<double> & q) {
    // Floor only the entries that actually carry reference mass. Masked
    // entries (p == 0) contribute nothing and must not perturb the result by
    // renormalising the whole reconstructed distribution.
    double s = 0.0;
    for (size_t i = 0; i < p.size(); ++i) {
        if (p[i] > 0.0) {
            s += p[i] * std::log(p[i] / std::max(q[i], kProbabilityFloor));
        }
    }
    return s < 0.0 ? 0.0 : s;
}

std::vector<uint32_t> topk_indices(const std::vector<double> & p, uint32_t k) {
    std::vector<uint32_t> idx(p.size());
    std::iota(idx.begin(), idx.end(), 0u);
    const uint32_t kk = std::min<uint32_t>(k, uint32_t(p.size()));
    std::partial_sort(idx.begin(), idx.begin() + kk, idx.end(),
                      [&p](uint32_t a, uint32_t b) {
                          if (p[a] != p[b]) {
                              return p[a] > p[b];
                          }
                          return a < b;
                      });
    idx.resize(kk);
    return idx;
}

double dot_d(const std::vector<double> & a, const std::vector<double> & b) {
    double s = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        s += a[i] * b[i];
    }
    return s;
}

double norm_d(const std::vector<double> & a) { return std::sqrt(dot_d(a, a)); }

double cosine_d(const std::vector<double> & a, const std::vector<double> & b) {
    const double na = norm_d(a);
    const double nb = norm_d(b);
    if (na <= 0.0 && nb <= 0.0) {
        return 1.0;
    }
    if (na <= 0.0 || nb <= 0.0) {
        return 0.0;
    }
    return dot_d(a, b) / (na * nb);
}

double relative_l2(const std::vector<double> & ref,
                   const std::vector<double> & rec) {
    double diff2 = 0.0;
    double ref2 = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const double d = rec[i] - ref[i];
        diff2 += d * d;
        ref2 += ref[i] * ref[i];
    }
    const double refn = std::sqrt(ref2);
    if (refn <= 1.0e-12) {
        return std::sqrt(diff2);
    }
    return std::sqrt(diff2) / refn;
}

double proxy_weight(uint32_t r, uint32_t d, uint32_t dim) {
    const double x = double(uint64_t(r + 1) * uint64_t(d + 1));
    return std::cos(0.5 * x) / std::sqrt(double(dim));
}

std::vector<double> proxy_logits(const std::vector<double> & output,
                                 uint32_t proxy_dim) {
    std::vector<double> out(proxy_dim, 0.0);
    const uint32_t dim = uint32_t(output.size());
    for (uint32_t r = 0; r < proxy_dim; ++r) {
        double s = 0.0;
        for (uint32_t d = 0; d < dim; ++d) {
            s += proxy_weight(r, d, dim) * output[d];
        }
        out[r] = s;
    }
    return out;
}

Status compute_query_attention(const float * keys, const float * values,
                               const float * query, uint32_t tokens,
                               uint32_t dim, uint32_t position, bool causal,
                               double scale, std::vector<double> & probs,
                               std::vector<double> & output,
                               uint32_t & visible, double & entropy) {
    probs.assign(tokens, 0.0);
    std::vector<double> scores(tokens, 0.0);
    double max_score = -std::numeric_limits<double>::infinity();
    visible = 0;
    for (uint32_t j = 0; j < tokens; ++j) {
        if (causal && j > position) {
            continue;
        }
        ++visible;
        double s = 0.0;
        for (uint32_t d = 0; d < dim; ++d) {
            s += double(query[d]) * double(keys[size_t(j) * dim + d]);
        }
        s *= scale;
        if (!std::isfinite(s)) {
            return make_rejected("non-finite-attention-score");
        }
        scores[j] = s;
        if (s > max_score) {
            max_score = s;
        }
    }
    if (visible == 0) {
        return make_rejected("empty-visible-set");
    }
    double sum = 0.0;
    for (uint32_t j = 0; j < tokens; ++j) {
        if (causal && j > position) {
            continue;
        }
        const double e = std::exp(scores[j] - max_score);
        probs[j] = e;
        sum += e;
    }
    if (!(sum > 0.0) || !std::isfinite(sum)) {
        return make_rejected("softmax-degenerate");
    }
    entropy = 0.0;
    for (double & p : probs) {
        p /= sum;
        if (p > 0.0) {
            entropy -= p * std::log(p);
        }
    }
    output.assign(dim, 0.0);
    for (uint32_t j = 0; j < tokens; ++j) {
        const double p = probs[j];
        if (p == 0.0) {
            continue;
        }
        for (uint32_t d = 0; d < dim; ++d) {
            output[d] += p * double(values[size_t(j) * dim + d]);
        }
    }
    for (double x : output) {
        if (!std::isfinite(x)) {
            return make_rejected("non-finite-attention-output");
        }
    }
    return make_ok();
}

void quantize_matrix(const float * in, size_t n, uint32_t bits,
                     std::vector<float> & out, uint64_t & bytes) {
    double max_abs = 0.0;
    for (size_t i = 0; i < n; ++i) {
        max_abs = std::max(max_abs, std::fabs(double(in[i])));
    }
    const int32_t qmax = int32_t((1u << (bits - 1u)) - 1u);
    const double scale = max_abs > 0.0 ? max_abs / double(qmax) : 1.0;
    out.resize(n);
    for (size_t i = 0; i < n; ++i) {
        double q = std::round(double(in[i]) / scale);
        q = std::max(-double(qmax), std::min(double(qmax), q));
        out[i] = float(q * scale);
    }
    bytes = (uint64_t(n) * bits + 7u) / 8u + 4u;
}

CodecOutput codec_fail(const Status & status) {
    CodecOutput out;
    out.status = status;
    return out;
}

} // namespace

std::string sha256_hex(const void * data, size_t len) {
    return sha256_hex_impl(data, len);
}

std::string sha256_hex(const std::string & bytes) {
    return sha256_hex_impl(bytes.data(), bytes.size());
}

std::string tensor_sha256(const std::vector<float> & tensor) {
    return sha256_hex_impl(tensor.data(), tensor.size() * sizeof(float));
}

// -----------------------------------------------------------------------------
// Shape / input
// -----------------------------------------------------------------------------

bool AttentionShape::consistent() const noexcept {
    if (layers == 0 || heads == 0 || tokens == 0 || dim == 0) {
        return false;
    }
    const unsigned long long limit =
        static_cast<unsigned long long>(std::numeric_limits<size_t>::max());
    unsigned long long product = static_cast<unsigned long long>(layers);
    const unsigned long long factors[3] = {
        static_cast<unsigned long long>(heads),
        static_cast<unsigned long long>(tokens),
        static_cast<unsigned long long>(dim)};
    for (unsigned long long f : factors) {
        if (f != 0 && product > limit / f) {
            return false;
        }
        product *= f;
    }
    return true;
}

size_t AttentionShape::kv_elements() const noexcept {
    if (!consistent()) {
        return 0;
    }
    return size_t(layers) * size_t(heads) * size_t(tokens) * size_t(dim);
}

double attention_scale(const AttentionInput & input) noexcept {
    if (input.scale > 0.0 && std::isfinite(input.scale)) {
        return input.scale;
    }
    if (input.shape.dim == 0) {
        return 1.0;
    }
    return 1.0 / std::sqrt(double(input.shape.dim));
}

Status resolve_attention_queries(AttentionInput & input) {
    const AttentionShape & s = input.shape;
    if (!s.consistent()) {
        return make_nodata("invalid-shape");
    }
    if (input.queries == 0) {
        input.queries = 1;
        if (input.query_positions.empty()) {
            input.query_positions.assign(1, s.tokens - 1u);
        }
    }
    if (input.query_positions.empty()) {
        if (input.queries == s.tokens) {
            input.query_positions.resize(input.queries);
            for (uint32_t i = 0; i < input.queries; ++i) {
                input.query_positions[i] = i;
            }
        } else if (input.queries <= s.tokens) {
            input.query_positions.resize(input.queries);
            for (uint32_t i = 0; i < input.queries; ++i) {
                input.query_positions[i] = s.tokens - input.queries + i;
            }
        } else {
            return make_rejected("query-count-exceeds-tokens");
        }
    }
    size_t query_elements = 0;
    if (!checked_product({size_t(s.layers), size_t(s.heads),
                          size_t(input.queries), size_t(s.dim)},
                         query_elements)) {
        return make_rejected("query-shape-overflow");
    }
    if (input.query.empty()) {
        input.query.resize(query_elements);
        for (uint32_t layer = 0; layer < s.layers; ++layer) {
            for (uint32_t head = 0; head < s.heads; ++head) {
                for (uint32_t qi = 0; qi < input.queries; ++qi) {
                    SplitMix64 rng(
                        mix_seed(input.query_seed, layer, head, qi));
                    const size_t base =
                        ((size_t(layer) * s.heads + head) * input.queries + qi) *
                        s.dim;
                    for (uint32_t d = 0; d < s.dim; ++d) {
                        input.query[base + d] = float(rng.signed_unit());
                    }
                }
            }
        }
    }
    return validate_attention_input(input);
}

Status validate_attention_input(const AttentionInput & input,
                                std::string * detail) {
    const AttentionShape & s = input.shape;
    auto fail = [detail](const Status & st) {
        if (detail != nullptr) {
            *detail = st.token();
        }
        return st;
    };
    if (s.layers == 0) {
        return fail(make_nodata("no-layers"));
    }
    if (s.heads == 0) {
        return fail(make_nodata("no-heads"));
    }
    if (s.tokens == 0) {
        return fail(make_nodata("no-tokens"));
    }
    if (s.dim == 0) {
        return fail(make_nodata("no-dim"));
    }
    if (!s.consistent()) {
        return fail(make_rejected("shape-overflow"));
    }
    const size_t expected = s.kv_elements();
    if (input.keys.size() != expected) {
        return fail(make_rejected("keys-shape-mismatch"));
    }
    if (input.values.size() != expected) {
        return fail(make_rejected("values-shape-mismatch"));
    }
    for (float x : input.keys) {
        if (!std::isfinite(x)) {
            return fail(make_rejected("non-finite-keys"));
        }
    }
    for (float x : input.values) {
        if (!std::isfinite(x)) {
            return fail(make_rejected("non-finite-values"));
        }
    }
    if (input.queries > 0) {
        size_t q_expected = 0;
        if (!checked_product({size_t(s.layers), size_t(s.heads),
                              size_t(input.queries), s.dim},
                             q_expected)) {
            return fail(make_rejected("query-shape-overflow"));
        }
        if (input.query.size() != q_expected) {
            return fail(make_rejected("query-shape-mismatch"));
        }
        for (float x : input.query) {
            if (!std::isfinite(x)) {
                return fail(make_rejected("non-finite-query"));
            }
        }
        if (!input.query_positions.empty() &&
            input.query_positions.size() != input.queries) {
            return fail(make_rejected("query-positions-mismatch"));
        }
        for (uint32_t pos : input.query_positions) {
            if (pos >= s.tokens) {
                return fail(make_rejected("query-position-out-of-range"));
            }
        }
    } else {
        if (!input.query.empty()) {
            return fail(make_rejected("query-without-query-count"));
        }
        if (!input.query_positions.empty()) {
            return fail(make_rejected("query-positions-without-query-count"));
        }
    }
    if (!(input.scale == 0.0 ||
          (std::isfinite(input.scale) && input.scale > 0.0))) {
        return fail(make_rejected("invalid-scale"));
    }
    if (detail != nullptr) {
        *detail = "OBSERVED";
    }
    return make_ok();
}

// -----------------------------------------------------------------------------
// Synthetic fixtures
// -----------------------------------------------------------------------------

const char * attention_pattern_name(AttentionPattern pattern) noexcept {
    switch (pattern) {
        case AttentionPattern::Clustered:
            return "clustered";
        case AttentionPattern::LowRank:
            return "low-rank";
        case AttentionPattern::Outlier:
            return "outlier";
        case AttentionPattern::Periodic:
            return "periodic";
        case AttentionPattern::HighEntropy:
            return "high-entropy";
        case AttentionPattern::Needle:
            return "needle";
    }
    return "unknown";
}

AttentionInput make_synthetic_attention_input(const SyntheticAttentionSpec & spec) {
    AttentionInput in;
    in.shape.layers = spec.layers;
    in.shape.heads = spec.heads;
    in.shape.tokens = spec.tokens;
    in.shape.dim = spec.dim;
    if (!in.shape.consistent()) {
        return in;
    }
    const size_t n = in.shape.kv_elements();
    in.keys.assign(n, 0.0f);
    in.values.assign(n, 0.0f);
    SplitMix64 rng(spec.seed);

    // Per head cluster centres for K and V.
    std::vector<double> k_centres(size_t(spec.heads) * spec.clusters * spec.dim);
    std::vector<double> v_centres(size_t(spec.heads) * spec.clusters * spec.dim);
    for (double & x : k_centres) {
        x = rng.signed_unit();
    }
    for (double & x : v_centres) {
        x = rng.signed_unit();
    }
    std::vector<double> low_a(size_t(spec.layers) * spec.heads * spec.low_rank);
    std::vector<double> low_b(size_t(spec.layers) * spec.heads * spec.low_rank *
                             spec.dim);
    for (double & x : low_a) {
        x = rng.signed_unit();
    }
    for (double & x : low_b) {
        x = rng.signed_unit();
    }

    for (uint32_t l = 0; l < spec.layers; ++l) {
        for (uint32_t h = 0; h < spec.heads; ++h) {
            for (uint32_t t = 0; t < spec.tokens; ++t) {
                const size_t base =
                    ((size_t(l) * spec.heads + h) * spec.tokens + t) * spec.dim;
                for (uint32_t d = 0; d < spec.dim; ++d) {
                    double k = 0.0;
                    double v = 0.0;
                    switch (spec.pattern) {
                        case AttentionPattern::Clustered: {
                            const uint32_t c = t % spec.clusters;
                            const size_t ci =
                                (size_t(h) * spec.clusters + c) * spec.dim + d;
                            k = k_centres[ci] + spec.noise * rng.signed_unit();
                            v = v_centres[ci] + spec.noise * rng.signed_unit();
                            break;
                        }
                        case AttentionPattern::LowRank: {
                            for (uint32_t r = 0; r < spec.low_rank; ++r) {
                                const double a =
                                    low_a[(size_t(l) * spec.heads + h) *
                                              spec.low_rank +
                                          r];
                                const double b =
                                    low_b[((size_t(l) * spec.heads + h) *
                                               spec.low_rank +
                                           r) *
                                              spec.dim +
                                          d];
                                k += a * b * std::cos(double(t + 1) * 0.3);
                                v += a * b * std::sin(double(t + 1) * 0.2);
                            }
                            k += spec.noise * rng.signed_unit();
                            v += spec.noise * rng.signed_unit();
                            break;
                        }
                        case AttentionPattern::Outlier: {
                            k = spec.noise * rng.signed_unit();
                            v = spec.noise * rng.signed_unit();
                            if (t % 7u == 0u && d == 0u) {
                                k = spec.outlier_scale;
                                v = -spec.outlier_scale;
                            }
                            break;
                        }
                        case AttentionPattern::Periodic: {
                            const double f = double(d + 1) * 0.25;
                            k = std::sin(f * double(t + 1)) +
                                spec.noise * rng.signed_unit();
                            v = std::cos(f * double(t + 1)) +
                                spec.noise * rng.signed_unit();
                            break;
                        }
                        case AttentionPattern::HighEntropy: {
                            k = rng.signed_unit();
                            v = rng.signed_unit();
                            break;
                        }
                        case AttentionPattern::Needle: {
                            k = spec.noise * rng.signed_unit();
                            v = spec.noise * rng.signed_unit();
                            if (spec.needles > 0 &&
                                t == (h * 5u + 3u) % spec.tokens) {
                                k = spec.needle_scale;
                                v = spec.needle_scale;
                            }
                            break;
                        }
                    }
                    in.keys[base + d] = float(k);
                    in.values[base + d] = float(v);
                }
            }
        }
    }

    in.queries = std::min(spec.queries == 0 ? 1u : spec.queries, spec.tokens);
    in.query_seed = spec.seed ^ 0x5155455259455331ULL;
    in.query_positions.resize(in.queries);
    for (uint32_t i = 0; i < in.queries; ++i) {
        in.query_positions[i] = spec.tokens - in.queries + i;
    }
    const size_t qn =
        size_t(spec.layers) * spec.heads * in.queries * spec.dim;
    in.query.resize(qn);
    for (uint32_t l = 0; l < spec.layers; ++l) {
        for (uint32_t h = 0; h < spec.heads; ++h) {
            for (uint32_t qi = 0; qi < in.queries; ++qi) {
                const uint32_t pos = in.query_positions[qi];
                const size_t qbase =
                    ((size_t(l) * spec.heads + h) * in.queries + qi) * spec.dim;
                for (uint32_t d = 0; d < spec.dim; ++d) {
                    // Correlate the query with the visible K rows so attention
                    // is not uniformly flat, then add seeded noise.
                    double acc = 0.0;
                    const uint32_t visible = pos + 1u;
                    for (uint32_t t = 0; t < visible; ++t) {
                        const size_t kbase =
                            ((size_t(l) * spec.heads + h) * spec.tokens + t) *
                                spec.dim +
                            d;
                        acc += double(in.keys[kbase]);
                    }
                    acc /= double(visible);
                    in.query[qbase + d] =
                        float(acc + 0.25 * rng.signed_unit());
                }
            }
        }
    }
    in.data_provenance = "SYNTHETIC";
    in.query_provenance = "SYNTHETIC";
    return in;
}

// -----------------------------------------------------------------------------
// Exact attention trace
// -----------------------------------------------------------------------------

Status compute_attention_trace(const AttentionInput & input,
                               AttentionTrace & out) {
    const Status valid = validate_attention_input(input);
    if (!valid.ok()) {
        return valid;
    }
    if (input.queries == 0 || input.query.empty() ||
        input.query_positions.empty()) {
        return make_rejected("queries-unresolved");
    }
    out = AttentionTrace{};
    out.shape = input.shape;
    out.queries = input.queries;
    out.scale = attention_scale(input);
    out.causal = input.causal;
    const AttentionShape & s = input.shape;
    const size_t block = size_t(s.tokens) * s.dim;
    out.rows.reserve(size_t(s.layers) * s.heads * input.queries);
    for (uint32_t l = 0; l < s.layers; ++l) {
        for (uint32_t h = 0; h < s.heads; ++h) {
            const size_t base = (size_t(l) * s.heads + h) * block;
            for (uint32_t qi = 0; qi < input.queries; ++qi) {
                const size_t qbase =
                    ((size_t(l) * s.heads + h) * input.queries + qi) * s.dim;
                AttentionQueryTrace row;
                row.layer = l;
                row.head = h;
                row.query = qi;
                row.position = input.query_positions[qi];
                const Status st = compute_query_attention(
                    input.keys.data() + base, input.values.data() + base,
                    input.query.data() + qbase, s.tokens, s.dim, row.position,
                    input.causal, out.scale, row.probabilities, row.output,
                    row.visible, row.entropy);
                if (!st.ok()) {
                    return st;
                }
                out.rows.push_back(std::move(row));
            }
        }
    }
    return make_ok();
}

// -----------------------------------------------------------------------------
// Distribution divergence
// -----------------------------------------------------------------------------

Status compare_attention_distributions(const std::vector<double> & ref,
                                       const std::vector<double> & rec,
                                       uint32_t top_k,
                                       DistributionDivergence & out) {
    if (ref.empty() || ref.size() != rec.size()) {
        return make_rejected("distribution-size-mismatch");
    }
    if (top_k == 0 || top_k > ref.size()) {
        return make_rejected("invalid-top-k");
    }
    std::vector<double> p(ref.size(), 0.0);
    std::vector<double> q(rec.size(), 0.0);
    double psum = 0.0;
    double qsum = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        if (!std::isfinite(ref[i]) || !std::isfinite(rec[i]) || ref[i] < 0.0 ||
            rec[i] < 0.0) {
            return make_rejected("invalid-distribution");
        }
        psum += ref[i];
        qsum += rec[i];
    }
    if (!(psum > 0.0) || !(qsum > 0.0) || !std::isfinite(psum) ||
        !std::isfinite(qsum)) {
        return make_rejected("degenerate-distribution");
    }
    for (size_t i = 0; i < ref.size(); ++i) {
        p[i] = ref[i] / psum;
        q[i] = rec[i] / qsum;
    }
    out = DistributionDivergence{};
    out.top_k = top_k;
    out.softmax_kl = kl_nats(p, q);
    double tv = 0.0;
    for (size_t i = 0; i < p.size(); ++i) {
        tv += std::fabs(p[i] - q[i]);
    }
    out.softmax_tv = 0.5 * tv;
    std::vector<double> m(p.size(), 0.0);
    for (size_t i = 0; i < p.size(); ++i) {
        m[i] = 0.5 * (p[i] + q[i]);
    }
    out.softmax_js = 0.5 * kl_nats(p, m) + 0.5 * kl_nats(q, m);

    const std::vector<uint32_t> tp = topk_indices(p, top_k);
    const std::vector<uint32_t> tq = topk_indices(q, top_k);
    std::set<uint32_t> sq(tq.begin(), tq.end());
    uint32_t common = 0;
    double mass_p = 0.0;
    double mass_q = 0.0;
    for (uint32_t idx : tp) {
        mass_p += p[idx];
        mass_q += q[idx];
        if (sq.count(idx) != 0) {
            ++common;
        }
    }
    out.topk_overlap = double(common) / double(top_k);
    out.topk_retention = mass_p > 0.0 ? mass_q / mass_p : 0.0;
    out.entropy_shift = entropy_nats(q) - entropy_nats(p);
    return make_ok();
}

// -----------------------------------------------------------------------------
// Codecs
// -----------------------------------------------------------------------------

CodecOutput codec_identity(const float * keys, const float * values,
                           uint32_t tokens, uint32_t dim) {
    CodecOutput out;
    out.status = make_ok();
    const size_t n = size_t(tokens) * dim;
    out.keys.assign(keys, keys + n);
    out.values.assign(values, values + n);
    out.encoded_bytes = uint64_t(n) * 4u * 2u;
    return out;
}

CodecOutput codec_fp16(const float * keys, const float * values,
                       uint32_t tokens, uint32_t dim) {
    CodecOutput out;
    out.status = make_ok();
    const size_t n = size_t(tokens) * dim;
    out.keys.resize(n);
    out.values.resize(n);
    for (size_t i = 0; i < n; ++i) {
        out.keys[i] = half_to_float(float_to_half(keys[i]));
        out.values[i] = half_to_float(float_to_half(values[i]));
    }
    out.encoded_bytes = uint64_t(n) * 2u * 2u;
    return out;
}

CodecOutput codec_naive_quant(const float * keys, const float * values,
                             uint32_t tokens, uint32_t dim, uint32_t bits) {
    if (bits < 2 || bits > 16) {
        return codec_fail(make_nodata("invalid-quant-bits"));
    }
    CodecOutput out;
    out.status = make_ok();
    const size_t n = size_t(tokens) * dim;
    uint64_t kb = 0;
    uint64_t vb = 0;
    quantize_matrix(keys, n, bits, out.keys, kb);
    quantize_matrix(values, n, bits, out.values, vb);
    out.encoded_bytes = kb + vb;
    return out;
}

CodecOutput codec_rotate_quant(const float * keys, const float * values,
                              uint32_t tokens, uint32_t dim, uint32_t bits) {
    if (bits < 2 || bits > 16) {
        return codec_fail(make_nodata("invalid-quant-bits"));
    }
    if (!is_power_of_two(dim)) {
        return codec_fail(make_nodata("rotate-requires-power-of-two-dim"));
    }
    const size_t n = size_t(tokens) * dim;
    std::vector<float> rk(n);
    std::vector<float> rv(n);
    std::vector<double> row(dim);
    for (uint32_t t = 0; t < tokens; ++t) {
        for (uint32_t d = 0; d < dim; ++d) {
            row[d] = double(keys[size_t(t) * dim + d]);
        }
        fwht(row);
        for (uint32_t d = 0; d < dim; ++d) {
            rk[size_t(t) * dim + d] = float(row[d]);
        }
        for (uint32_t d = 0; d < dim; ++d) {
            row[d] = double(values[size_t(t) * dim + d]);
        }
        fwht(row);
        for (uint32_t d = 0; d < dim; ++d) {
            rv[size_t(t) * dim + d] = float(row[d]);
        }
    }
    CodecOutput out;
    out.status = make_ok();
    uint64_t kb = 0;
    uint64_t vb = 0;
    std::vector<float> qk;
    std::vector<float> qv;
    quantize_matrix(rk.data(), n, bits, qk, kb);
    quantize_matrix(rv.data(), n, bits, qv, vb);
    out.keys.resize(n);
    out.values.resize(n);
    for (uint32_t t = 0; t < tokens; ++t) {
        for (uint32_t d = 0; d < dim; ++d) {
            row[d] = double(qk[size_t(t) * dim + d]);
        }
        fwht(row);
        for (uint32_t d = 0; d < dim; ++d) {
            out.keys[size_t(t) * dim + d] = float(row[d]);
        }
        for (uint32_t d = 0; d < dim; ++d) {
            row[d] = double(qv[size_t(t) * dim + d]);
        }
        fwht(row);
        for (uint32_t d = 0; d < dim; ++d) {
            out.values[size_t(t) * dim + d] = float(row[d]);
        }
    }
    out.encoded_bytes = kb + vb;
    return out;
}

CodecOutput codec_v_only_quant(const float * keys, const float * values,
                              uint32_t tokens, uint32_t dim, uint32_t bits) {
    if (bits < 2 || bits > 16) {
        return codec_fail(make_nodata("invalid-quant-bits"));
    }
    CodecOutput out;
    out.status = make_ok();
    const size_t n = size_t(tokens) * dim;
    out.keys.assign(keys, keys + n);
    uint64_t vb = 0;
    quantize_matrix(values, n, bits, out.values, vb);
    out.encoded_bytes = uint64_t(n) * 4u + vb;
    return out;
}

CodecOutput codec_k_only_quant(const float * keys, const float * values,
                              uint32_t tokens, uint32_t dim, uint32_t bits) {
    if (bits < 2 || bits > 16) {
        return codec_fail(make_nodata("invalid-quant-bits"));
    }
    CodecOutput out;
    out.status = make_ok();
    const size_t n = size_t(tokens) * dim;
    uint64_t kb = 0;
    quantize_matrix(keys, n, bits, out.keys, kb);
    out.values.assign(values, values + n);
    out.encoded_bytes = kb + uint64_t(n) * 4u;
    return out;
}

CodecOutput codec_kvql_like(const float * keys, const float * values,
                           uint32_t tokens, uint32_t dim) {
    CodecOutput out;
    out.status = make_ok();
    const size_t n = size_t(tokens) * dim;
    out.keys.resize(n);
    const uint64_t sign_bytes = uint64_t(tokens) * ((uint64_t(dim) + 7u) / 8u);
    const uint64_t scale_bytes = uint64_t(tokens) * 4u;
    for (uint32_t t = 0; t < tokens; ++t) {
        double ss = 0.0;
        for (uint32_t d = 0; d < dim; ++d) {
            const double x = double(keys[size_t(t) * dim + d]);
            ss += x * x;
        }
        const double rms = std::sqrt(ss / double(dim));
        for (uint32_t d = 0; d < dim; ++d) {
            const float x = keys[size_t(t) * dim + d];
            out.keys[size_t(t) * dim + d] = float(x >= 0.0f ? rms : -rms);
        }
    }
    uint64_t vb = 0;
    quantize_matrix(values, n, 8, out.values, vb);
    out.encoded_bytes = sign_bytes + scale_bytes + vb;
    return out;
}

Status AttentionCodecRegistry::add(const AttentionCodecEntry & entry) {
    if (entry.id.empty()) {
        return make_rejected("empty-codec-id");
    }
    if (!entry.callback) {
        return make_rejected("missing-codec-callback");
    }
    for (const AttentionCodecEntry & e : entries_) {
        if (e.id == entry.id) {
            return make_rejected("duplicate-codec:" + entry.id);
        }
    }
    entries_.push_back(entry);
    return make_ok();
}

const AttentionCodecEntry * AttentionCodecRegistry::find(
        const std::string & id) const {
    for (const AttentionCodecEntry & e : entries_) {
        if (e.id == id) {
            return &e;
        }
    }
    return nullptr;
}

AttentionCodecRegistry make_control_codec_set() {
    // Seam: external codec lanes (SHARD, ASTR, KVQL-family, ...) adapt through
    // AttentionCodecCallback by encoding/decoding one [tokens][dim] K/V block
    // and reporting the actual wire byte count. This module deliberately does
    // not include those headers, so it stays ABI-free and link-independent.
    AttentionCodecRegistry r;
    auto add = [&r](AttentionCodecEntry e) {
        (void)r.add(std::move(e));
    };
    add({"identity_fp32", "control", "bit-exact fp32 identity (None control)",
         true, true, codec_identity});
    add({"fp16", "control", "round-to-nearest-even IEEE fp16", false, true,
         codec_fp16});
    add({"naive_int8", "quant", "symmetric per-matrix int8", false, true,
         [](const float * k, const float * v, uint32_t t, uint32_t d) {
             return codec_naive_quant(k, v, t, d, 8);
         }});
    add({"naive_int4", "quant", "symmetric per-matrix int4", false, true,
         [](const float * k, const float * v, uint32_t t, uint32_t d) {
             return codec_naive_quant(k, v, t, d, 4);
         }});
    add({"rotate_int8", "rotate", "normalized FWHT then int8", false, true,
         [](const float * k, const float * v, uint32_t t, uint32_t d) {
             return codec_rotate_quant(k, v, t, d, 8);
         }});
    add({"rotate_int4", "rotate", "normalized FWHT then int4", false, true,
         [](const float * k, const float * v, uint32_t t, uint32_t d) {
             return codec_rotate_quant(k, v, t, d, 4);
         }});
    add({"v_only_int8", "ablation", "exact K, int8 V (V-output probe)", false,
         true,
         [](const float * k, const float * v, uint32_t t, uint32_t d) {
             return codec_v_only_quant(k, v, t, d, 8);
         }});
    add({"k_only_int8", "ablation", "int8 K, exact V (softmax probe)", false,
         true,
         [](const float * k, const float * v, uint32_t t, uint32_t d) {
             return codec_k_only_quant(k, v, t, d, 8);
         }});
    add({"kvql_sign1_int8", "kvql-like",
         "1-bit K sign + per-row RMS scale, int8 V", false, true,
         codec_kvql_like});
    return r;
}

// -----------------------------------------------------------------------------
// Metrics JSON
// -----------------------------------------------------------------------------

std::string metrics_canonical_json(const AttentionQualityMetrics & m) {
    std::string s = "{";
    s += "\"defined\":" + json_bool(m.defined);
    s += ",\"blocks\":" + std::to_string(m.blocks);
    s += ",\"queries\":" + std::to_string(m.queries);
    s += ",\"top_k\":" + std::to_string(m.top_k);
    s += ",\"key_relative_frobenius\":" + fmt_double(m.key_relative_frobenius);
    s += ",\"value_relative_frobenius\":" +
         fmt_double(m.value_relative_frobenius);
    s += ",\"softmax_kl\":" + fmt_double(m.softmax_kl);
    s += ",\"softmax_tv\":" + fmt_double(m.softmax_tv);
    s += ",\"softmax_js\":" + fmt_double(m.softmax_js);
    s += ",\"topk_overlap\":" + fmt_double(m.topk_overlap);
    s += ",\"topk_retention\":" + fmt_double(m.topk_retention);
    s += ",\"entropy_shift\":" + fmt_double(m.entropy_shift);
    s += ",\"output_relative_error\":" + fmt_double(m.output_relative_error);
    s += ",\"output_cosine\":" + fmt_double(m.output_cosine);
    s += ",\"logits_relative_error\":" + fmt_double(m.logits_relative_error);
    s += ",\"logits_cosine\":" + fmt_double(m.logits_cosine);
    s += ",\"raw_bytes\":" + std::to_string(m.raw_bytes);
    s += ",\"encoded_bytes\":" + std::to_string(m.encoded_bytes);
    s += ",\"compression_ratio\":" + fmt_double(m.compression_ratio);
    s += "}";
    return s;
}

std::string metrics_sha256(const AttentionQualityMetrics & metrics) {
    return sha256_hex(metrics_canonical_json(metrics));
}

// -----------------------------------------------------------------------------
// Pareto
// -----------------------------------------------------------------------------

const char * pareto_metric_name(ParetoMetric metric) noexcept {
    switch (metric) {
        case ParetoMetric::OutputRelativeError:
            return "output-relative-error";
        case ParetoMetric::SoftmaxKl:
            return "softmax-kl";
        case ParetoMetric::SoftmaxTv:
            return "softmax-tv";
    }
    return "unknown";
}

ParetoAnalysis analyze_pareto(const std::vector<ParetoPoint> & points) {
    ParetoAnalysis out;
    struct P {
        std::string id;
        double error;
        double ratio;
    };
    std::vector<P> ps;
    ps.reserve(points.size());
    for (const ParetoPoint & p : points) {
        const double e = std::isfinite(p.error)
                             ? p.error
                             : std::numeric_limits<double>::infinity();
        const double r = std::isfinite(p.ratio)
                             ? p.ratio
                             : -std::numeric_limits<double>::infinity();
        ps.push_back(P{p.id, e, r});
    }
    const size_t n = ps.size();
    if (n == 0) {
        return out;
    }
    auto dominates = [](const P & a, const P & b) {
        const bool no_worse = a.error <= b.error && a.ratio >= b.ratio;
        const bool strictly_better = a.error < b.error || a.ratio > b.ratio;
        return no_worse && strictly_better;
    };
    std::vector<uint32_t> dominated_count(n, 0);
    for (size_t i = 0; i < n; ++i) {
        for (size_t j = 0; j < n; ++j) {
            if (i == j) {
                continue;
            }
            if (dominates(ps[j], ps[i])) {
                ++dominated_count[i];
                out.dominance.push_back(DominanceRelation{ps[j].id, ps[i].id});
            }
        }
    }
    std::vector<uint32_t> order(n);
    std::iota(order.begin(), order.end(), 0u);
    std::sort(order.begin(), order.end(), [&ps](uint32_t a, uint32_t b) {
        if (ps[a].error != ps[b].error) {
            return ps[a].error < ps[b].error;
        }
        if (ps[a].ratio != ps[b].ratio) {
            return ps[a].ratio > ps[b].ratio;
        }
        return ps[a].id < ps[b].id;
    });
    std::vector<uint32_t> pareto_rank(n, 0);
    std::vector<uint32_t> remaining(n);
    std::iota(remaining.begin(), remaining.end(), 0u);
    uint32_t rank = 1;
    while (!remaining.empty()) {
        std::vector<uint32_t> front;
        for (uint32_t i : remaining) {
            bool dominated = false;
            for (uint32_t j : remaining) {
                if (i != j && dominates(ps[j], ps[i])) {
                    dominated = true;
                    break;
                }
            }
            if (!dominated) {
                front.push_back(i);
            }
        }
        if (front.empty()) {
            front = remaining;
        }
        for (uint32_t i : front) {
            pareto_rank[i] = rank;
        }
        std::vector<uint32_t> next;
        for (uint32_t i : remaining) {
            if (std::find(front.begin(), front.end(), i) == front.end()) {
                next.push_back(i);
            }
        }
        remaining.swap(next);
        ++rank;
    }
    for (size_t pos = 0; pos < n; ++pos) {
        const uint32_t i = order[pos];
        ParetoRankEntry e;
        e.id = ps[i].id;
        e.error_rank = uint32_t(pos + 1);
        e.pareto_rank = pareto_rank[i];
        e.on_frontier = pareto_rank[i] == 1;
        e.dominated_by = dominated_count[i];
        out.ranking.push_back(std::move(e));
    }
    for (const ParetoRankEntry & e : out.ranking) {
        if (e.on_frontier) {
            out.frontier_ids.push_back(e.id);
        }
    }
    return out;
}

// -----------------------------------------------------------------------------
// Evaluator
// -----------------------------------------------------------------------------

namespace {

CodecEvalRow evaluate_one_codec(const AttentionInput & input,
                                const AttentionTrace & ref,
                                const AttentionCodecEntry & entry,
                                const AttentionEvalConfig & cfg) {
    CodecEvalRow row;
    row.codec_id = entry.id;
    row.family = entry.family;
    row.synthetic_baseline = entry.synthetic_baseline;
    row.is_control = entry.lossless_control;
    row.status = make_ok();
    row.metrics.top_k = cfg.top_k;
    if (cfg.top_k == 0 || cfg.top_k > input.shape.tokens) {
        row.status = make_rejected("invalid-top-k");
        row.metrics.defined = false;
        row.metrics_sha256 = metrics_sha256(row.metrics);
        return row;
    }
    if (cfg.proxy_logits == 0) {
        row.status = make_rejected("invalid-proxy-logits");
        row.metrics.defined = false;
        row.metrics_sha256 = metrics_sha256(row.metrics);
        return row;
    }
    const AttentionShape & s = input.shape;
    const size_t block = size_t(s.tokens) * s.dim;
    const uint64_t blocks = uint64_t(s.layers) * s.heads;
    if (blocks > uint64_t(std::numeric_limits<uint32_t>::max())) {
        row.status = make_rejected("block-count-overflow");
        row.metrics_sha256 = metrics_sha256(row.metrics);
        return row;
    }
    if (uint64_t(block) > std::numeric_limits<uint64_t>::max() / 8u) {
        row.status = make_rejected("raw-bytes-overflow");
        row.metrics_sha256 = metrics_sha256(row.metrics);
        return row;
    }
    const uint64_t per_block_bytes = uint64_t(block) * 8u;
    if (blocks > std::numeric_limits<uint64_t>::max() / per_block_bytes) {
        row.status = make_rejected("raw-bytes-overflow");
        row.metrics_sha256 = metrics_sha256(row.metrics);
        return row;
    }
    uint64_t raw_bytes = blocks * per_block_bytes;

    double k_diff2 = 0.0;
    double k_ref2 = 0.0;
    double v_diff2 = 0.0;
    double v_ref2 = 0.0;
    double sum_kl = 0.0;
    double sum_tv = 0.0;
    double sum_js = 0.0;
    double sum_overlap = 0.0;
    double sum_retention = 0.0;
    double sum_entropy_shift = 0.0;
    double sum_output_rel = 0.0;
    double sum_output_cos = 0.0;
    double sum_logits_rel = 0.0;
    double sum_logits_cos = 0.0;
    uint64_t metric_count = 0;
    uint64_t encoded_bytes = 0;

    std::vector<double> rec_probs;
    std::vector<double> rec_output;
    std::vector<double> ref_logits;
    std::vector<double> rec_logits;

    for (uint32_t l = 0; l < s.layers; ++l) {
        for (uint32_t h = 0; h < s.heads; ++h) {
            const size_t base = (size_t(l) * s.heads + h) * block;
            const CodecOutput co = entry.callback(
                input.keys.data() + base, input.values.data() + base,
                s.tokens, s.dim);
            if (!co.status.ok()) {
                row.status = co.status;
                row.metrics.defined = false;
                row.metrics_sha256 = metrics_sha256(row.metrics);
                return row;
            }
            if (co.keys.size() != block || co.values.size() != block) {
                row.status = make_rejected("codec-shape-mismatch");
                row.metrics.defined = false;
                row.metrics_sha256 = metrics_sha256(row.metrics);
                return row;
            }
            for (size_t i = 0; i < block; ++i) {
                if (!std::isfinite(co.keys[i]) ||
                    !std::isfinite(co.values[i])) {
                    row.status = make_rejected("codec-non-finite");
                    row.metrics.defined = false;
                    row.metrics_sha256 = metrics_sha256(row.metrics);
                    return row;
                }
                const double kd = double(co.keys[i]) -
                                  double(input.keys[base + i]);
                const double vd = double(co.values[i]) -
                                  double(input.values[base + i]);
                k_diff2 += kd * kd;
                k_ref2 += double(input.keys[base + i]) *
                          double(input.keys[base + i]);
                v_diff2 += vd * vd;
                v_ref2 += double(input.values[base + i]) *
                          double(input.values[base + i]);
            }
            if (encoded_bytes >
                std::numeric_limits<uint64_t>::max() - co.encoded_bytes) {
                row.status = make_rejected("encoded-bytes-overflow");
                row.metrics.defined = false;
                row.metrics_sha256 = metrics_sha256(row.metrics);
                return row;
            }
            encoded_bytes += co.encoded_bytes;

            for (uint32_t qi = 0; qi < input.queries; ++qi) {
                const size_t qbase =
                    ((size_t(l) * s.heads + h) * input.queries + qi) * s.dim;
                const size_t ref_index =
                    ((size_t(l) * s.heads + h) * input.queries + qi);
                const AttentionQueryTrace & ref_row = ref.rows[ref_index];
                uint32_t visible = 0;
                double entropy = 0.0;
                const Status st = compute_query_attention(
                    co.keys.data(), co.values.data(), input.query.data() + qbase,
                    s.tokens, s.dim, ref_row.position, input.causal,
                    ref.scale, rec_probs, rec_output, visible, entropy);
                if (!st.ok()) {
                    row.status = st;
                    row.metrics.defined = false;
                    row.metrics_sha256 = metrics_sha256(row.metrics);
                    return row;
                }
                const uint32_t effective_k =
                    std::min(cfg.top_k, ref_row.visible);
                DistributionDivergence div;
                const Status dst = compare_attention_distributions(
                    ref_row.probabilities, rec_probs, effective_k, div);
                if (!dst.ok()) {
                    row.status = dst;
                    row.metrics.defined = false;
                    row.metrics_sha256 = metrics_sha256(row.metrics);
                    return row;
                }
                sum_kl += div.softmax_kl;
                sum_tv += div.softmax_tv;
                sum_js += div.softmax_js;
                sum_overlap += div.topk_overlap;
                sum_retention += div.topk_retention;
                sum_entropy_shift += div.entropy_shift;

                const double out_rel =
                    relative_l2(ref_row.output, rec_output);
                sum_output_rel += out_rel;
                sum_output_cos += cosine_d(ref_row.output, rec_output);

                ref_logits = proxy_logits(ref_row.output, cfg.proxy_logits);
                rec_logits = proxy_logits(rec_output, cfg.proxy_logits);
                sum_logits_rel += relative_l2(ref_logits, rec_logits);
                sum_logits_cos += cosine_d(ref_logits, rec_logits);
                ++metric_count;
            }
        }
    }
    if (encoded_bytes == 0) {
        row.status = make_nodata("codec-zero-bytes");
        row.metrics.defined = false;
        row.metrics_sha256 = metrics_sha256(row.metrics);
        return row;
    }
    if (metric_count == 0) {
        row.status = make_nodata("no-attention-queries");
        row.metrics.defined = false;
        row.metrics_sha256 = metrics_sha256(row.metrics);
        return row;
    }
    if (metric_count > uint64_t(std::numeric_limits<uint32_t>::max())) {
        row.status = make_rejected("query-count-overflow");
        row.metrics.defined = false;
        row.metrics_sha256 = metrics_sha256(row.metrics);
        return row;
    }
    AttentionQualityMetrics & m = row.metrics;
    m.defined = true;
    m.blocks = uint32_t(blocks);
    m.queries = uint32_t(metric_count);
    const double inv = 1.0 / double(metric_count);
    m.softmax_kl = sum_kl * inv;
    m.softmax_tv = sum_tv * inv;
    m.softmax_js = sum_js * inv;
    m.topk_overlap = sum_overlap * inv;
    m.topk_retention = sum_retention * inv;
    m.entropy_shift = sum_entropy_shift * inv;
    m.output_relative_error = sum_output_rel * inv;
    m.output_cosine = sum_output_cos * inv;
    m.logits_relative_error = sum_logits_rel * inv;
    m.logits_cosine = sum_logits_cos * inv;
    m.key_relative_frobenius =
        k_ref2 > 0.0 ? std::sqrt(k_diff2 / k_ref2) : std::sqrt(k_diff2);
    m.value_relative_frobenius =
        v_ref2 > 0.0 ? std::sqrt(v_diff2 / v_ref2) : std::sqrt(v_diff2);
    m.raw_bytes = raw_bytes;
    m.encoded_bytes = encoded_bytes;
    m.compression_ratio = double(raw_bytes) / double(encoded_bytes);
    row.metrics_sha256 = metrics_sha256(m);
    return row;
}

const CodecEvalRow * find_row(const std::vector<CodecEvalRow> & rows,
                             const std::string & id) {
    for (const CodecEvalRow & r : rows) {
        if (r.codec_id == id) {
            return &r;
        }
    }
    return nullptr;
}

void seal_report(AttentionEvalReport & report) {
    report.receipt_json = report_canonical_json(report);
    report.receipt_sha256 = sha256_hex(report.receipt_json);
}

} // namespace

AttentionEvalReport evaluate_attention_compression(
        const AttentionEvalRequest & request,
        const AttentionCodecRegistry & registry) {
    AttentionEvalReport report;
    report.scope = scope_note();
    report.control_id = request.config.control_id;
    AttentionInput input = request.input;
    const Status resolved = resolve_attention_queries(input);
    if (!resolved.ok()) {
        report.status = resolved;
        seal_report(report);
        return report;
    }
    report.data_provenance = input.data_provenance;
    report.query_provenance = input.query_provenance;
    if (input.data_provenance.rfind("OBSERVED", 0) == 0) {
        report.fixture_label = "OBSERVED";
    } else if (input.data_provenance.empty() ||
               input.data_provenance.rfind("SYNTHETIC", 0) == 0) {
        report.fixture_label = "SYNTHETIC";
    } else {
        report.fixture_label = "UNLABELED";
    }
    report.keys_sha256 = tensor_sha256(input.keys);
    report.values_sha256 = tensor_sha256(input.values);
    report.queries_sha256 = tensor_sha256(input.query);

    AttentionTrace ref;
    const Status traced = compute_attention_trace(input, ref);
    if (!traced.ok()) {
        report.status = traced;
        seal_report(report);
        return report;
    }

    const AttentionCodecEntry * control =
        registry.find(request.config.control_id);
    report.control_defined = control != nullptr;
    Status overall = make_ok();
    if (control == nullptr) {
        if (request.config.require_lossless_control) {
            overall = make_rejected("missing-lossless-control");
        }
    } else if (!control->lossless_control) {
        overall = make_rejected("control-not-lossless");
    }

    std::vector<const AttentionCodecEntry *> selected;
    if (request.codec_ids.empty()) {
        for (const AttentionCodecEntry & e : registry.entries()) {
            selected.push_back(&e);
        }
    } else {
        std::set<std::string> seen;
        for (const std::string & id : request.codec_ids) {
            if (!seen.insert(id).second) {
                continue;
            }
            const AttentionCodecEntry * e = registry.find(id);
            if (e != nullptr) {
                selected.push_back(e);
            } else {
                CodecEvalRow row;
                row.codec_id = id;
                row.family = "missing";
                row.status = make_nodata("codec-not-found:" + id);
                row.metrics_sha256 = metrics_sha256(row.metrics);
                report.rows.push_back(std::move(row));
            }
        }
    }
    if (registry.size() == 0 && request.codec_ids.empty() && overall.ok()) {
        overall = make_nodata("no-codecs");
    }

    for (const AttentionCodecEntry * e : selected) {
        report.rows.push_back(
            evaluate_one_codec(input, ref, *e, request.config));
    }

    const CodecEvalRow * control_row =
        find_row(report.rows, request.config.control_id);
    if (control != nullptr && control_row != nullptr &&
        control_row->status.ok() && control_row->metrics.defined) {
        const AttentionQualityMetrics & cm = control_row->metrics;
        const bool output_ok =
            cm.output_relative_error <=
            request.config.control_max_output_error;
        const bool kl_ok =
            cm.softmax_kl <= request.config.control_max_softmax_kl;
        const bool ratio_ok =
            std::fabs(cm.compression_ratio - 1.0) <=
            request.config.control_ratio_tolerance;
        report.control_matched = output_ok && kl_ok && ratio_ok;
        if (!report.control_matched && overall.ok()) {
            overall = make_rejected("control-mismatch");
        }
    } else if (control != nullptr && overall.ok()) {
        overall = make_rejected("control-evaluation-failed");
    }

    std::vector<ParetoPoint> points;
    bool any_ok = false;
    for (const CodecEvalRow & row : report.rows) {
        if (!row.status.ok() || !row.metrics.defined) {
            continue;
        }
        any_ok = true;
        double error = row.metrics.output_relative_error;
        switch (request.config.pareto_metric) {
            case ParetoMetric::OutputRelativeError:
                error = row.metrics.output_relative_error;
                break;
            case ParetoMetric::SoftmaxKl:
                error = row.metrics.softmax_kl;
                break;
            case ParetoMetric::SoftmaxTv:
                error = row.metrics.softmax_tv;
                break;
        }
        points.push_back(ParetoPoint{row.codec_id, error,
                                     row.metrics.compression_ratio});
    }
    report.pareto = analyze_pareto(points);
    if (!any_ok && overall.ok()) {
        overall = make_nodata("no-observed-codecs");
    }
    report.status = overall;
    seal_report(report);
    return report;
}

AttentionEvalReport evaluate_attention_fixture(
        const AttentionInput & input, const AttentionCodecRegistry & registry,
        const AttentionEvalConfig & config) {
    AttentionEvalRequest request;
    request.input = input;
    request.config = config;
    return evaluate_attention_compression(request, registry);
}

// -----------------------------------------------------------------------------
// Report JSON / seal
// -----------------------------------------------------------------------------

std::string report_canonical_json(const AttentionEvalReport & report) {
    std::string s = "{";
    s += "\"module\":" + json_string(module_version());
    s += ",\"execution_class\":" + json_string(report.execution_class);
    s += ",\"scope\":" + json_string(report.scope);
    s += ",\"status\":" + json_string(report.status.token());
    s += ",\"data_provenance\":" + json_string(report.data_provenance);
    s += ",\"query_provenance\":" + json_string(report.query_provenance);
    s += ",\"fixture_label\":" + json_string(report.fixture_label);
    s += ",\"keys_sha256\":" + json_string(report.keys_sha256);
    s += ",\"values_sha256\":" + json_string(report.values_sha256);
    s += ",\"queries_sha256\":" + json_string(report.queries_sha256);
    s += ",\"control\":{";
    s += "\"id\":" + json_string(report.control_id);
    s += ",\"defined\":" + json_bool(report.control_defined);
    s += ",\"matched\":" + json_bool(report.control_matched);
    s += "}";
    s += ",\"rows\":[";
    for (size_t i = 0; i < report.rows.size(); ++i) {
        const CodecEvalRow & r = report.rows[i];
        if (i != 0) {
            s += ",";
        }
        s += "{";
        s += "\"codec_id\":" + json_string(r.codec_id);
        s += ",\"family\":" + json_string(r.family);
        s += ",\"control\":" + json_bool(r.is_control);
        s += ",\"synthetic_baseline\":" + json_bool(r.synthetic_baseline);
        s += ",\"status\":" + json_string(r.status.token());
        s += ",\"metrics_sha256\":" + json_string(r.metrics_sha256);
        s += ",\"metrics\":" + metrics_canonical_json(r.metrics);
        s += "}";
    }
    s += "]";
    s += ",\"pareto\":{";
    s += "\"frontier\":[";
    for (size_t i = 0; i < report.pareto.frontier_ids.size(); ++i) {
        if (i != 0) {
            s += ",";
        }
        s += json_string(report.pareto.frontier_ids[i]);
    }
    s += "],\"dominance\":[";
    for (size_t i = 0; i < report.pareto.dominance.size(); ++i) {
        if (i != 0) {
            s += ",";
        }
        s += "{\"dominator\":" +
             json_string(report.pareto.dominance[i].dominator) +
             ",\"dominated\":" +
             json_string(report.pareto.dominance[i].dominated) + "}";
    }
    s += "],\"ranking\":[";
    for (size_t i = 0; i < report.pareto.ranking.size(); ++i) {
        const ParetoRankEntry & e = report.pareto.ranking[i];
        if (i != 0) {
            s += ",";
        }
        s += "{";
        s += "\"id\":" + json_string(e.id);
        s += ",\"error_rank\":" + std::to_string(e.error_rank);
        s += ",\"pareto_rank\":" + std::to_string(e.pareto_rank);
        s += ",\"on_frontier\":" + json_bool(e.on_frontier);
        s += ",\"dominated_by\":" + std::to_string(e.dominated_by);
        s += "}";
    }
    s += "]}}";
    return s;
}

std::string report_seal_sha256(const AttentionEvalReport & report) {
    return sha256_hex(report_canonical_json(report));
}

bool verify_report_seal(const AttentionEvalReport & report) {
    if (report.receipt_sha256.empty()) {
        return false;
    }
    return report.receipt_sha256 == report_seal_sha256(report);
}

// -----------------------------------------------------------------------------
// Captured KV reader
// -----------------------------------------------------------------------------

namespace {

uint32_t read_u32_le(const uint8_t * p) {
    return uint32_t(p[0]) | (uint32_t(p[1]) << 8) | (uint32_t(p[2]) << 16) |
           (uint32_t(p[3]) << 24);
}

float read_f32_le(const uint8_t * p) {
    const uint32_t bits = read_u32_le(p);
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

} // namespace

std::string default_capture_path() {
    return "/tmp/opencode/r214/capture/kv_extract.bin";
}

CapturedKvResult parse_captured_kv(const uint8_t * data, size_t len,
                                   const std::string & source,
                                   const CaptureLimits & limits) {
    CapturedKvResult res;
    if (data == nullptr || len == 0) {
        res.status = make_nodata("capture-empty");
        return res;
    }
    if (uint64_t(len) > limits.max_file_bytes) {
        res.status = make_nodata("capture-size-limit");
        return res;
    }
    static const char magic[8] = {'K', 'V', 'E', 'X', '0', '0', '0', '1'};
    if (len < kCapturedKvHeaderBytes ||
        std::memcmp(data, magic, sizeof(magic)) != 0) {
        res.status = make_rejected("capture-bad-magic");
        return res;
    }
    size_t off = 8;
    uint32_t hdr[7] = {0, 0, 0, 0, 0, 0, 0};
    for (uint32_t & x : hdr) {
        x = read_u32_le(data + off);
        off += 4;
    }
    if (hdr[0] != 1u) {
        res.status = make_nodata("capture-unsupported-version");
        return res;
    }
    CapturedKvBundle bundle;
    bundle.slots = hdr[1];
    bundle.cells = hdr[2];
    bundle.n_head_kv = hdr[3];
    bundle.head_dim = hdr[4];
    bundle.v_trans = hdr[5];
    bundle.source = source;
    bundle.file_bytes = uint64_t(len);
    if (bundle.slots == 0 || bundle.slots > limits.max_slots ||
        bundle.cells == 0 || bundle.cells > limits.max_cells ||
        bundle.n_head_kv == 0 || bundle.head_dim == 0) {
        res.status = make_rejected("capture-invalid-shape");
        return res;
    }
    const uint64_t expected_cols =
        uint64_t(bundle.n_head_kv) * uint64_t(bundle.head_dim);
    if (expected_cols == 0 || expected_cols > limits.max_cols) {
        res.status = make_nodata("capture-cols-limit");
        return res;
    }
    for (uint32_t s = 0; s < bundle.slots; ++s) {
        if (off + 12 > len) {
            res.status = make_rejected("capture-truncated-layer");
            return res;
        }
        CapturedKvSlot slot;
        slot.attn_slot = read_u32_le(data + off);
        slot.rows = read_u32_le(data + off + 4);
        slot.cols = read_u32_le(data + off + 8);
        off += 12;
        if (slot.rows == 0 || slot.rows > limits.max_cells ||
            slot.rows != bundle.cells || slot.cols == 0 ||
            slot.cols > limits.max_cols ||
            uint64_t(slot.cols) != expected_cols) {
            res.status = make_rejected("capture-invalid-layer-shape");
            return res;
        }
        const uint64_t n = uint64_t(slot.rows) * uint64_t(slot.cols);
        if (n > limits.max_elements) {
            res.status = make_nodata("capture-elements-limit");
            return res;
        }
        if (n * 8ull > uint64_t(len - off)) {
            res.status = make_rejected("capture-truncated-layer-data");
            return res;
        }
        slot.keys.resize(size_t(n));
        slot.values.resize(size_t(n));
        for (size_t i = 0; i < size_t(n); ++i) {
            slot.keys[i] = read_f32_le(data + off);
            off += 4;
        }
        for (size_t i = 0; i < size_t(n); ++i) {
            slot.values[i] = read_f32_le(data + off);
            off += 4;
        }
        for (float x : slot.keys) {
            if (!std::isfinite(x)) {
                res.status = make_rejected("capture-non-finite");
                return res;
            }
        }
        for (float x : slot.values) {
            if (!std::isfinite(x)) {
                res.status = make_rejected("capture-non-finite");
                return res;
            }
        }
        bundle.layers.push_back(std::move(slot));
    }
    if (off != len) {
        res.status = make_rejected("capture-trailing-bytes");
        return res;
    }
    bundle.sha256 = sha256_hex(data, len);
    res.status = make_ok();
    res.bundle = std::move(bundle);
    return res;
}

CapturedKvResult load_captured_kv_file(const std::string & path,
                                      const CaptureLimits & limits) {
    CapturedKvResult res;
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) {
        res.status = make_nodata("capture-missing-or-unreadable");
        return res;
    }
    const std::streamoff size = f.tellg();
    if (size < 0 || uint64_t(size) > limits.max_file_bytes) {
        res.status = make_nodata("capture-size-limit");
        return res;
    }
    f.seekg(0, std::ios::beg);
    std::vector<uint8_t> bytes(static_cast<size_t>(size));
    if (size > 0 &&
        !f.read(reinterpret_cast<char *>(bytes.data()), size)) {
        res.status = make_nodata("capture-read-failed");
        return res;
    }
    return parse_captured_kv(bytes.data(), bytes.size(), path, limits);
}

Status make_capture_attention_input(const CapturedKvBundle & bundle,
                                    uint32_t slot_index,
                                    const CaptureQuerySpec & spec,
                                    AttentionInput & out) {
    if (slot_index >= bundle.layers.size()) {
        return make_rejected("capture-slot-out-of-range");
    }
    if (bundle.n_head_kv == 0 || bundle.head_dim == 0) {
        return make_rejected("capture-invalid-shape");
    }
    const CapturedKvSlot & slot = bundle.layers[slot_index];
    if (uint64_t(slot.cols) !=
        uint64_t(bundle.n_head_kv) * uint64_t(bundle.head_dim)) {
        return make_rejected("capture-invalid-layer-shape");
    }
    out = AttentionInput{};
    out.shape.layers = 1;
    out.shape.heads = bundle.n_head_kv;
    out.shape.tokens = slot.rows;
    out.shape.dim = bundle.head_dim;
    if (!out.shape.consistent()) {
        return make_rejected("capture-invalid-shape");
    }
    const size_t n = out.shape.kv_elements();
    out.keys.assign(n, 0.0f);
    out.values.assign(n, 0.0f);
    const uint32_t heads = bundle.n_head_kv;
    const uint32_t dim = bundle.head_dim;
    for (uint32_t t = 0; t < slot.rows; ++t) {
        for (uint32_t h = 0; h < heads; ++h) {
            for (uint32_t d = 0; d < dim; ++d) {
                const size_t src = size_t(t) * slot.cols + size_t(h) * dim + d;
                const size_t dst =
                    (size_t(h) * slot.rows + t) * dim + d;
                out.keys[dst] = slot.keys[src];
                out.values[dst] = slot.values[src];
            }
        }
    }
    uint32_t queries = spec.queries == 0 ? 1u : spec.queries;
    if (queries > slot.rows) {
        if (spec.spread_positions) {
            return make_rejected("capture-query-count-exceeds-tokens");
        }
        queries = slot.rows;
    }
    out.queries = queries;
    out.query_seed = spec.seed;
    out.query_positions.resize(queries);
    for (uint32_t i = 0; i < queries; ++i) {
        out.query_positions[i] =
            spec.spread_positions ? (slot.rows - queries + i)
                                  : (slot.rows - 1u);
    }
    out.data_provenance =
        "OBSERVED:captured-kv:slot=" + std::to_string(slot.attn_slot) +
        ":source=" + bundle.source;
    out.query_provenance = "SYNTHETIC:seeded-query";
    return resolve_attention_queries(out);
}

} // namespace kvae
} // namespace cyber_llama
