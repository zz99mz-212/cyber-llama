// R188 clean-room deterministic KV-compression quality / Pareto evaluation
// harness implementation. Classical scalar CPU, C++17 standard library only.

#include "cyber_llama/kv_quality_eval.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <sstream>
#include <utility>

namespace cyber_llama {
namespace kvqe {

const char * execution_class() noexcept { return "classical-cpu-deterministic"; }

const char * scope_note() noexcept {
    return "kv-compression-quality-harness:synthetic-fixtures-only:"
           "no-live-model-quality-claim:classical-cpu-no-quantum";
}

const char * module_version() noexcept { return "R188-kvqe-1"; }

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
// SHA-256 (standard FIPS 180-4, self-contained)
// -----------------------------------------------------------------------------

namespace {

inline uint32_t rotr32(uint32_t x, uint32_t n) {
    return (x >> n) | (x << (32u - n));
}

void sha256_transform(uint32_t state[8], const uint8_t block[64]) {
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
        0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u};

    uint32_t w[64];
    for (int i = 0; i < 16; ++i) {
        w[i] = (static_cast<uint32_t>(block[4 * i]) << 24) |
               (static_cast<uint32_t>(block[4 * i + 1]) << 16) |
               (static_cast<uint32_t>(block[4 * i + 2]) << 8) |
               static_cast<uint32_t>(block[4 * i + 3]);
    }
    for (int i = 16; i < 64; ++i) {
        const uint32_t s0 = rotr32(w[i - 15], 7) ^ rotr32(w[i - 15], 18) ^
                            (w[i - 15] >> 3);
        const uint32_t s1 = rotr32(w[i - 2], 17) ^ rotr32(w[i - 2], 19) ^
                            (w[i - 2] >> 10);
        w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }

    uint32_t a = state[0], b = state[1], c = state[2], d = state[3];
    uint32_t e = state[4], f = state[5], g = state[6], h = state[7];
    for (int i = 0; i < 64; ++i) {
        const uint32_t S1 = rotr32(e, 6) ^ rotr32(e, 11) ^ rotr32(e, 25);
        const uint32_t ch = (e & f) ^ ((~e) & g);
        const uint32_t t1 = h + S1 + ch + k[i] + w[i];
        const uint32_t S0 = rotr32(a, 2) ^ rotr32(a, 13) ^ rotr32(a, 22);
        const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        const uint32_t t2 = S0 + maj;
        h = g;
        g = f;
        f = e;
        e = d + t1;
        d = c;
        c = b;
        b = a;
        a = t1 + t2;
    }
    state[0] += a;
    state[1] += b;
    state[2] += c;
    state[3] += d;
    state[4] += e;
    state[5] += f;
    state[6] += g;
    state[7] += h;
}

std::string hex_from_bytes(const uint8_t * bytes, size_t n) {
    static const char * hex = "0123456789abcdef";
    std::string out;
    out.resize(n * 2);
    for (size_t i = 0; i < n; ++i) {
        out[2 * i] = hex[(bytes[i] >> 4) & 0xfu];
        out[2 * i + 1] = hex[bytes[i] & 0xfu];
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

std::string fmt_double(double x) {
    if (!std::isfinite(x)) {
        return "null";
    }
    if (x == 0.0) {
        x = 0.0; // normalise negative zero
    }
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%.17g", x);
    return std::string(buf);
}

std::string json_bool(bool b) { return b ? "true" : "false"; }

uint64_t fnv1a64_update(uint64_t h, const uint8_t * data, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        h ^= static_cast<uint64_t>(data[i]);
        h *= 1099511628211ULL;
    }
    return h;
}

void put_u16_le(uint8_t * p, uint16_t v) {
    p[0] = static_cast<uint8_t>(v & 0xffu);
    p[1] = static_cast<uint8_t>((v >> 8) & 0xffu);
}

void put_u32_le(uint8_t * p, uint32_t v) {
    for (int i = 0; i < 4; ++i) {
        p[i] = static_cast<uint8_t>((v >> (8 * i)) & 0xffu);
    }
}

void put_u64_le(uint8_t * p, uint64_t v) {
    for (int i = 0; i < 8; ++i) {
        p[i] = static_cast<uint8_t>((v >> (8 * i)) & 0xffu);
    }
}

uint16_t get_u16_le(const uint8_t * p) {
    return static_cast<uint16_t>(static_cast<uint16_t>(p[0]) |
                                 (static_cast<uint16_t>(p[1]) << 8));
}

uint32_t get_u32_le(const uint8_t * p) {
    uint32_t v = 0;
    for (int i = 0; i < 4; ++i) {
        v |= static_cast<uint32_t>(p[i]) << (8 * i);
    }
    return v;
}

uint64_t get_u64_le(const uint8_t * p) {
    uint64_t v = 0;
    for (int i = 0; i < 8; ++i) {
        v |= static_cast<uint64_t>(p[i]) << (8 * i);
    }
    return v;
}

float bits_to_float(uint32_t u) {
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

uint32_t float_to_bits(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    return u;
}

// Deterministic SplitMix64 PRNG; no std::random_device / wall clock.
struct Rng {
    uint64_t state;
    explicit Rng(uint64_t seed)
        : state(seed == 0 ? 0x9e3779b97f4a7c15ULL : seed) {}
    uint64_t next_u64() {
        uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }
    double uniform() {
        return (static_cast<double>(next_u64() >> 11) + 0.5) *
               (1.0 / 9007199254740992.0);
    }
    double normal() {
        double s = 0.0;
        for (int i = 0; i < 12; ++i) {
            s += uniform();
        }
        return s - 6.0;
    }
};

// -----------------------------------------------------------------------------
// Half precision conversion (IEEE-754 binary16, round-to-nearest-even)
// -----------------------------------------------------------------------------

uint16_t float_to_half_bits(float f) {
    const uint32_t x = float_to_bits(f);
    const uint16_t sign = static_cast<uint16_t>((x >> 16) & 0x8000u);
    const uint32_t exp = (x >> 23) & 0xffu;
    const uint32_t mant = x & 0x7fffffu;
    if (exp == 0xffu) {
        return static_cast<uint16_t>(sign | (mant != 0 ? 0x7e00u : 0x7c00u));
    }
    const int32_t e = static_cast<int32_t>(exp) - 127 + 15;
    if (e >= 31) {
        return static_cast<uint16_t>(sign | 0x7c00u);
    }
    if (e <= 0) {
        if (e < -10) {
            return sign;
        }
        const uint32_t m = mant | 0x800000u;
        const uint32_t shift = static_cast<uint32_t>(14 - e);
        uint32_t hm = m >> shift;
        const uint32_t rem = m & ((1u << shift) - 1u);
        const uint32_t halfway = 1u << (shift - 1u);
        if (rem > halfway || (rem == halfway && (hm & 1u) != 0u)) {
            ++hm;
        }
        return static_cast<uint16_t>(sign | hm);
    }
    uint32_t he = static_cast<uint32_t>(e);
    uint32_t hm = mant >> 13;
    const uint32_t rem = mant & 0x1fffu;
    if (rem > 0x1000u || (rem == 0x1000u && (hm & 1u) != 0u)) {
        ++hm;
        if (hm == 0x400u) {
            hm = 0u;
            ++he;
            if (he >= 31u) {
                return static_cast<uint16_t>(sign | 0x7c00u);
            }
        }
    }
    return static_cast<uint16_t>(sign | (he << 10) | hm);
}

float half_bits_to_float(uint16_t h) {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1fu;
    const uint32_t mant = h & 0x3ffu;
    uint32_t out = 0;
    if (exp == 0u) {
        if (mant == 0u) {
            out = sign;
        } else {
            uint32_t m = mant;
            int32_t e = -14;
            while ((m & 0x400u) == 0u) {
                m <<= 1;
                --e;
            }
            m &= 0x3ffu;
            out = sign | (static_cast<uint32_t>(e + 127) << 23) | (m << 13);
        }
    } else if (exp == 31u) {
        out = sign | 0x7f800000u | (mant << 13);
    } else {
        out = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    return bits_to_float(out);
}

} // namespace

std::string sha256_hex(const void * data, size_t len) {
    uint32_t state[8] = {0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
                         0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u};
    const uint8_t * bytes = static_cast<const uint8_t *>(data);
    const size_t full = len / 64;
    for (size_t i = 0; i < full; ++i) {
        sha256_transform(state, bytes + i * 64);
    }
    uint8_t tail[128];
    std::memset(tail, 0, sizeof(tail));
    const size_t rem = len % 64;
    if (rem > 0) {
        std::memcpy(tail, bytes + full * 64, rem);
    }
    tail[rem] = 0x80u;
    const size_t total_tail = (rem + 1 + 8 <= 64) ? 64 : 128;
    const uint64_t bitlen = static_cast<uint64_t>(len) * 8ull;
    for (int i = 0; i < 8; ++i) {
        tail[total_tail - 1 - i] = static_cast<uint8_t>((bitlen >> (8 * i)) & 0xffu);
    }
    sha256_transform(state, tail);
    if (total_tail == 128) {
        sha256_transform(state, tail + 64);
    }
    uint8_t digest[32];
    for (int i = 0; i < 8; ++i) {
        digest[4 * i + 0] = static_cast<uint8_t>((state[i] >> 24) & 0xffu);
        digest[4 * i + 1] = static_cast<uint8_t>((state[i] >> 16) & 0xffu);
        digest[4 * i + 2] = static_cast<uint8_t>((state[i] >> 8) & 0xffu);
        digest[4 * i + 3] = static_cast<uint8_t>(state[i] & 0xffu);
    }
    return hex_from_bytes(digest, 32);
}

std::string sha256_hex(const std::string & bytes) {
    return sha256_hex(bytes.data(), bytes.size());
}

// -----------------------------------------------------------------------------
// KvTensor
// -----------------------------------------------------------------------------

size_t KvTensor::elements() const noexcept {
    return static_cast<size_t>(heads) * static_cast<size_t>(tokens) *
           static_cast<size_t>(dim);
}

bool KvTensor::shape_consistent() const noexcept {
    if (heads == 0u || tokens == 0u || dim == 0u) {
        return false;
    }
    const size_t h = static_cast<size_t>(heads);
    const size_t t = static_cast<size_t>(tokens);
    const size_t d = static_cast<size_t>(dim);
    if (h > std::numeric_limits<size_t>::max() / t) {
        return false;
    }
    const size_t ht = h * t;
    if (d > std::numeric_limits<size_t>::max() / ht) {
        return false;
    }
    return data.size() == ht * d;
}

float * KvTensor::row(uint32_t head, uint32_t token) noexcept {
    const size_t base =
            (static_cast<size_t>(head) * static_cast<size_t>(tokens) +
             static_cast<size_t>(token)) *
            static_cast<size_t>(dim);
    return data.data() + base;
}

const float * KvTensor::row(uint32_t head, uint32_t token) const noexcept {
    const size_t base =
            (static_cast<size_t>(head) * static_cast<size_t>(tokens) +
             static_cast<size_t>(token)) *
            static_cast<size_t>(dim);
    return data.data() + base;
}

Status validate_tensor(const KvTensor & tensor, const std::string & label) {
    if (tensor.heads == 0u || tensor.tokens == 0u || tensor.dim == 0u) {
        return make_nodata("empty-tensor:" + label);
    }
    if (!tensor.shape_consistent()) {
        return make_rejected("shape-mismatch:" + label);
    }
    for (float v : tensor.data) {
        if (!std::isfinite(v)) {
            return make_rejected("nonfinite-input:" + label);
        }
    }
    return make_ok();
}

Status validate_queries_keys(const KvTensor & queries, const KvTensor & keys) {
    if (queries.heads != keys.heads || queries.dim != keys.dim) {
        return make_rejected("shape-mismatch:queries-vs-keys");
    }
    return make_ok();
}

std::string tensor_sha256(const KvTensor & tensor) {
    std::string bytes;
    bytes.reserve(kSnapshotHeaderBytes + tensor.data.size() * 4);
    uint8_t hdr[24];
    std::memcpy(hdr, "KVTS", 4);
    put_u32_le(hdr + 4, tensor.heads);
    put_u32_le(hdr + 8, tensor.tokens);
    put_u32_le(hdr + 12, tensor.dim);
    put_u32_le(hdr + 16, static_cast<uint32_t>(tensor.data.size() & 0xffffffffu));
    put_u32_le(hdr + 20, static_cast<uint32_t>((static_cast<uint64_t>(tensor.data.size()) >> 32) & 0xffffffffu));
    bytes.append(reinterpret_cast<const char *>(hdr), sizeof(hdr));
    for (float f : tensor.data) {
        uint8_t b[4];
        put_u32_le(b, float_to_bits(f));
        bytes.append(reinterpret_cast<const char *>(b), 4);
    }
    return sha256_hex(bytes);
}

// -----------------------------------------------------------------------------
// Synthetic generators
// -----------------------------------------------------------------------------

const char * pattern_name(KvPattern pattern) noexcept {
    switch (pattern) {
        case KvPattern::Clustered:
            return "clustered";
        case KvPattern::LowRank:
            return "lowrank";
        case KvPattern::Outlier:
            return "outlier";
        case KvPattern::Periodic:
            return "periodic";
        case KvPattern::HighEntropy:
            return "high-entropy";
        case KvPattern::NeedleInHaystack:
            return "needle-in-haystack";
    }
    return "unknown";
}

FixtureResult make_synthetic_fixture(const SyntheticSpec & spec) {
    FixtureResult fr;
    if (spec.heads == 0u || spec.tokens == 0u || spec.queries == 0u ||
        spec.dim == 0u || spec.clusters == 0u || spec.low_rank == 0u) {
        fr.status = make_nodata("invalid-spec");
        return fr;
    }
    if (!std::isfinite(spec.noise) || spec.noise < 0.0 ||
        !std::isfinite(spec.outlier_scale) || !std::isfinite(spec.needle_scale)) {
        fr.status = make_rejected("invalid-parameter");
        return fr;
    }
    const uint64_t key_elems =
            static_cast<uint64_t>(spec.heads) * spec.tokens * spec.dim;
    const uint64_t qry_elems =
            static_cast<uint64_t>(spec.heads) * spec.queries * spec.dim;
    const uint64_t limit = 4ull * 1024ull * 1024ull;
    if (key_elems > limit || qry_elems > limit ||
        key_elems + qry_elems > limit) {
        fr.status = make_nodata("fixture-too-large");
        return fr;
    }

    KvFixture fx;
    fx.keys.heads = spec.heads;
    fx.keys.tokens = spec.tokens;
    fx.keys.dim = spec.dim;
    fx.keys.data.assign(static_cast<size_t>(key_elems), 0.0f);
    fx.queries.heads = spec.heads;
    fx.queries.tokens = spec.queries;
    fx.queries.dim = spec.dim;
    fx.queries.data.assign(static_cast<size_t>(qry_elems), 0.0f);
    fx.fixture_label = "SYNTHETIC";
    fx.pattern = pattern_name(spec.pattern);

    Rng rng(spec.seed ^ (static_cast<uint64_t>(spec.pattern) * 0x9e3779b97f4a7c15ULL));
    const double pi = 3.14159265358979323846;

    for (uint32_t h = 0; h < spec.heads; ++h) {
        // Queries are deterministic standard-normal-ish vectors per head.
        for (uint32_t q = 0; q < spec.queries; ++q) {
            float * qrow = fx.queries.row(h, q);
            for (uint32_t d = 0; d < spec.dim; ++d) {
                qrow[d] = static_cast<float>(rng.normal());
            }
        }

        if (spec.pattern == KvPattern::Clustered) {
            std::vector<double> centroids(static_cast<size_t>(spec.clusters) *
                                          spec.dim);
            for (double & c : centroids) {
                c = rng.normal() * 2.0;
            }
            for (uint32_t t = 0; t < spec.tokens; ++t) {
                const uint32_t cidx = (t + h) % spec.clusters;
                float * krow = fx.keys.row(h, t);
                for (uint32_t d = 0; d < spec.dim; ++d) {
                    krow[d] = static_cast<float>(
                            centroids[static_cast<size_t>(cidx) * spec.dim + d] +
                            spec.noise * rng.normal());
                }
            }
        } else if (spec.pattern == KvPattern::LowRank) {
            const uint32_t r = std::min(spec.low_rank,
                                        std::min(spec.tokens, spec.dim));
            const size_t an = static_cast<size_t>(spec.tokens) * r;
            const size_t bn = static_cast<size_t>(r) * spec.dim;
            std::vector<double> a(an), b(bn);
            for (double & v : a) {
                v = rng.normal();
            }
            for (double & v : b) {
                v = rng.normal();
            }
            for (uint32_t t = 0; t < spec.tokens; ++t) {
                float * krow = fx.keys.row(h, t);
                for (uint32_t d = 0; d < spec.dim; ++d) {
                    double s = 0.0;
                    for (uint32_t k = 0; k < r; ++k) {
                        s += a[static_cast<size_t>(t) * r + k] *
                             b[static_cast<size_t>(k) * spec.dim + d];
                    }
                    krow[d] = static_cast<float>(s + spec.noise * rng.normal());
                }
            }
        } else if (spec.pattern == KvPattern::Outlier) {
            for (uint32_t t = 0; t < spec.tokens; ++t) {
                float * krow = fx.keys.row(h, t);
                for (uint32_t d = 0; d < spec.dim; ++d) {
                    double v = 0.25 * rng.normal();
                    if (d == 0u) {
                        v += spec.outlier_scale * (1.0 + 0.25 * rng.normal());
                    }
                    krow[d] = static_cast<float>(v);
                }
            }
        } else if (spec.pattern == KvPattern::Periodic) {
            for (uint32_t t = 0; t < spec.tokens; ++t) {
                float * krow = fx.keys.row(h, t);
                for (uint32_t d = 0; d < spec.dim; ++d) {
                    const double phase =
                            2.0 * pi * static_cast<double>(t) /
                                    static_cast<double>(spec.tokens) *
                                    static_cast<double>(1u + (d % 5u)) +
                            0.17 * static_cast<double>(d + h);
                    const double v = std::sin(phase) +
                                     0.35 * std::cos(2.0 * phase) +
                                     spec.noise * rng.normal();
                    krow[d] = static_cast<float>(v);
                }
            }
        } else if (spec.pattern == KvPattern::HighEntropy) {
            for (uint32_t t = 0; t < spec.tokens; ++t) {
                float * krow = fx.keys.row(h, t);
                for (uint32_t d = 0; d < spec.dim; ++d) {
                    krow[d] = static_cast<float>(rng.normal() * 2.0);
                }
            }
        } else if (spec.pattern == KvPattern::NeedleInHaystack) {
            for (uint32_t t = 0; t < spec.tokens; ++t) {
                float * krow = fx.keys.row(h, t);
                for (uint32_t d = 0; d < spec.dim; ++d) {
                    krow[d] = static_cast<float>(0.5 * rng.normal());
                }
            }
            const uint32_t max_needles =
                    std::min(spec.needles, std::min(spec.queries, spec.tokens));
            for (uint32_t j = 0; j < max_needles; ++j) {
                const uint32_t q = j;
                const uint32_t tok = spec.tokens - 1u - j;
                const float * qrow = fx.queries.row(h, q);
                double qnorm = 0.0;
                for (uint32_t d = 0; d < spec.dim; ++d) {
                    const double v = static_cast<double>(qrow[d]);
                    qnorm += v * v;
                }
                qnorm = std::sqrt(qnorm);
                if (qnorm <= 0.0) {
                    qnorm = 1.0;
                }
                float * krow = fx.keys.row(h, tok);
                for (uint32_t d = 0; d < spec.dim; ++d) {
                    const double unit = static_cast<double>(qrow[d]) / qnorm;
                    krow[d] = static_cast<float>(
                            unit * spec.needle_scale + spec.noise * rng.normal());
                }
                NeedleProbe probe;
                probe.head = h;
                probe.query = q;
                probe.token = tok;
                probe.top_k = 1u;
                fx.needles.push_back(probe);
            }
        }
    }
    fr.status = make_ok();
    fr.fixture = std::move(fx);
    return fr;
}

// -----------------------------------------------------------------------------
// Quality metrics
// -----------------------------------------------------------------------------

Status compute_tensor_quality(const KvTensor & ref, const KvTensor & rec,
                              TensorQuality & out) {
    out = TensorQuality{};
    Status st = validate_tensor(ref, "ref");
    if (!st.ok()) {
        return st;
    }
    st = validate_tensor(rec, "rec");
    if (!st.ok()) {
        return st;
    }
    if (ref.heads != rec.heads || ref.tokens != rec.tokens ||
        ref.dim != rec.dim) {
        return make_rejected("shape-mismatch:ref-vs-rec");
    }
    const size_t n = ref.data.size();
    double ref_sq = 0.0;
    double err_sq = 0.0;
    double abs_sum = 0.0;
    double max_abs = 0.0;
    double dot = 0.0;
    double rec_sq = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double a = static_cast<double>(ref.data[i]);
        const double b = static_cast<double>(rec.data[i]);
        const double diff = b - a;
        ref_sq += a * a;
        rec_sq += b * b;
        err_sq += diff * diff;
        dot += a * b;
        const double ad = std::fabs(diff);
        abs_sum += ad;
        if (ad > max_abs) {
            max_abs = ad;
        }
    }
    if (ref_sq <= 0.0) {
        return make_nodata("zero-reference-norm");
    }
    out.relative_frobenius = std::sqrt(err_sq / ref_sq);
    out.mae = abs_sum / static_cast<double>(n);
    if (rec_sq <= 0.0) {
        out.cosine_similarity = 0.0;
    } else {
        double cosv = dot / std::sqrt(ref_sq * rec_sq);
        if (cosv > 1.0) {
            cosv = 1.0;
        }
        if (cosv < -1.0) {
            cosv = -1.0;
        }
        out.cosine_similarity = cosv;
    }
    out.max_abs = max_abs;
    out.defined = true;
    return make_ok();
}

namespace {

void softmax_inplace(const std::vector<double> & logits,
                     std::vector<double> & probs) {
    const size_t n = logits.size();
    probs.resize(n);
    double mx = logits[0];
    for (size_t i = 1; i < n; ++i) {
        if (logits[i] > mx) {
            mx = logits[i];
        }
    }
    double sum = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double e = std::exp(logits[i] - mx);
        probs[i] = e;
        sum += e;
    }
    if (sum <= 0.0) {
        for (size_t i = 0; i < n; ++i) {
            probs[i] = 1.0 / static_cast<double>(n);
        }
        return;
    }
    for (size_t i = 0; i < n; ++i) {
        probs[i] /= sum;
    }
}

void compute_logits(const KvTensor & queries, const KvTensor & keys,
                    uint32_t head, uint32_t qidx,
                    std::vector<double> & logits) {
    const float * qrow = queries.row(head, qidx);
    const uint32_t dim = keys.dim;
    logits.resize(keys.tokens);
    const double inv_sqrt_d = 1.0 / std::sqrt(static_cast<double>(dim));
    for (uint32_t t = 0; t < keys.tokens; ++t) {
        const float * krow = keys.row(head, t);
        double s = 0.0;
        for (uint32_t d = 0; d < dim; ++d) {
            s += static_cast<double>(qrow[d]) * static_cast<double>(krow[d]);
        }
        logits[t] = s * inv_sqrt_d;
    }
}

std::vector<uint32_t> topk_indices(const std::vector<double> & probs,
                                   uint32_t k) {
    const size_t n = probs.size();
    std::vector<uint32_t> idx(n);
    for (size_t i = 0; i < n; ++i) {
        idx[i] = static_cast<uint32_t>(i);
    }
    std::sort(idx.begin(), idx.end(), [&probs](uint32_t a, uint32_t b) {
        if (probs[a] != probs[b]) {
            return probs[a] > probs[b];
        }
        return a < b;
    });
    idx.resize(k);
    return idx;
}

} // namespace

Status compute_attention_quality(const KvTensor & queries,
                                 const KvTensor & keys_ref,
                                 const KvTensor & keys_rec,
                                 uint32_t top_k,
                                 AttentionQuality & out) {
    out = AttentionQuality{};
    Status st = validate_tensor(queries, "queries");
    if (!st.ok()) {
        return st;
    }
    st = validate_tensor(keys_ref, "keys_ref");
    if (!st.ok()) {
        return st;
    }
    st = validate_tensor(keys_rec, "keys_rec");
    if (!st.ok()) {
        return st;
    }
    st = validate_queries_keys(queries, keys_ref);
    if (!st.ok()) {
        return st;
    }
    st = validate_queries_keys(queries, keys_rec);
    if (!st.ok()) {
        return st;
    }
    if (keys_ref.tokens != keys_rec.tokens) {
        return make_rejected("shape-mismatch:keys-ref-vs-rec");
    }
    if (top_k == 0u || top_k > keys_ref.tokens) {
        return make_rejected("invalid-topk");
    }

    double sum_logit_abs = 0.0;
    double max_logit_abs = 0.0;
    double sum_logit_err_sq = 0.0;
    double sum_logit_ref_sq = 0.0;
    double sum_kl = 0.0;
    double sum_js = 0.0;
    double sum_overlap = 0.0;
    double sum_retention = 0.0;
    uint64_t count = 0;

    std::vector<double> lref, lrec, pref, prec, mid;
    for (uint32_t h = 0; h < queries.heads; ++h) {
        for (uint32_t q = 0; q < queries.tokens; ++q) {
            compute_logits(queries, keys_ref, h, q, lref);
            compute_logits(queries, keys_rec, h, q, lrec);
            const size_t n = lref.size();
            for (size_t t = 0; t < n; ++t) {
                const double diff = lrec[t] - lref[t];
                const double ad = std::fabs(diff);
                sum_logit_abs += ad;
                if (ad > max_logit_abs) {
                    max_logit_abs = ad;
                }
                sum_logit_err_sq += diff * diff;
                sum_logit_ref_sq += lref[t] * lref[t];
            }
            softmax_inplace(lref, pref);
            softmax_inplace(lrec, prec);
            mid.resize(n);
            double kl = 0.0;
            double js = 0.0;
            for (size_t t = 0; t < n; ++t) {
                const double p = pref[t];
                const double r = prec[t];
                mid[t] = 0.5 * (p + r);
                if (p > 0.0) {
                    const double rc = r > 1.0e-300 ? r : 1.0e-300;
                    kl += p * std::log(p / rc);
                }
            }
            if (kl < 0.0) {
                kl = 0.0;
            }
            for (size_t t = 0; t < n; ++t) {
                const double p = pref[t];
                const double r = prec[t];
                const double m = mid[t] > 1.0e-300 ? mid[t] : 1.0e-300;
                if (p > 0.0) {
                    js += 0.5 * p * std::log(p / m);
                }
                if (r > 0.0) {
                    js += 0.5 * r * std::log(r / m);
                }
            }
            if (js < 0.0) {
                js = 0.0;
            }
            const std::vector<uint32_t> iref = topk_indices(pref, top_k);
            const std::vector<uint32_t> irec = topk_indices(prec, top_k);
            uint32_t overlap = 0;
            for (uint32_t a : iref) {
                for (uint32_t b : irec) {
                    if (a == b) {
                        ++overlap;
                        break;
                    }
                }
            }
            double ref_mass = 0.0;
            double rec_mass = 0.0;
            for (uint32_t a : iref) {
                ref_mass += pref[a];
                rec_mass += prec[a];
            }
            const double retention = ref_mass > 0.0 ? rec_mass / ref_mass : 0.0;
            sum_kl += kl;
            sum_js += js;
            sum_overlap += static_cast<double>(overlap) /
                           static_cast<double>(top_k);
            sum_retention += retention;
            ++count;
        }
    }
    if (sum_logit_ref_sq <= 0.0) {
        return make_nodata("zero-reference-logit-norm");
    }
    const double inv_count = 1.0 / static_cast<double>(count);
    out.defined = true;
    out.heads = queries.heads;
    out.queries = queries.tokens;
    out.tokens = keys_ref.tokens;
    out.top_k = top_k;
    out.logit_mae = sum_logit_abs /
                    static_cast<double>(count * keys_ref.tokens);
    out.logit_max_abs = max_logit_abs;
    out.logit_rel_frobenius = std::sqrt(sum_logit_err_sq / sum_logit_ref_sq);
    out.softmax_kl = sum_kl * inv_count;
    out.softmax_js = sum_js * inv_count;
    out.topk_overlap = sum_overlap * inv_count;
    out.topk_retention = sum_retention * inv_count;
    return make_ok();
}

Status compute_needle_quality(const KvTensor & queries,
                              const KvTensor & keys_ref,
                              const KvTensor & keys_rec,
                              const std::vector<NeedleProbe> & probes,
                              NeedleQuality & out) {
    out = NeedleQuality{};
    Status st = validate_tensor(queries, "queries");
    if (!st.ok()) {
        out.status = st;
        return st;
    }
    st = validate_tensor(keys_ref, "keys_ref");
    if (!st.ok()) {
        out.status = st;
        return st;
    }
    st = validate_tensor(keys_rec, "keys_rec");
    if (!st.ok()) {
        out.status = st;
        return st;
    }
    st = validate_queries_keys(queries, keys_ref);
    if (!st.ok()) {
        out.status = st;
        return st;
    }
    st = validate_queries_keys(queries, keys_rec);
    if (!st.ok()) {
        out.status = st;
        return st;
    }
    if (keys_ref.tokens != keys_rec.tokens) {
        st = make_rejected("shape-mismatch:keys-ref-vs-rec");
        out.status = st;
        return st;
    }
    if (probes.empty()) {
        out.status = make_nodata("no-needle-probes");
        out.defined = false;
        return make_ok();
    }
    for (const NeedleProbe & p : probes) {
        if (p.head >= queries.heads || p.query >= queries.tokens ||
            p.token >= keys_ref.tokens || p.top_k == 0u ||
            p.top_k > keys_ref.tokens) {
            st = make_rejected("needle-probe-out-of-range");
            out.status = st;
            out.defined = false;
            return st;
        }
    }
    std::vector<double> lref, lrec, pref, prec;
    uint32_t hits = 0;
    double sum_ratio = 0.0;
    for (const NeedleProbe & p : probes) {
        compute_logits(queries, keys_ref, p.head, p.query, lref);
        compute_logits(queries, keys_rec, p.head, p.query, lrec);
        softmax_inplace(lref, pref);
        softmax_inplace(lrec, prec);
        const std::vector<uint32_t> irec = topk_indices(prec, p.top_k);
        bool hit = false;
        for (uint32_t idx : irec) {
            if (idx == p.token) {
                hit = true;
                break;
            }
        }
        if (hit) {
            ++hits;
        }
        const double pr = pref[p.token];
        const double qr = prec[p.token];
        sum_ratio += pr > 0.0 ? qr / pr : 0.0;
    }
    out.total = static_cast<uint32_t>(probes.size());
    out.hits = hits;
    out.recall = static_cast<double>(hits) / static_cast<double>(probes.size());
    out.mean_mass_ratio = sum_ratio / static_cast<double>(probes.size());
    out.defined = true;
    out.status = make_ok();
    return make_ok();
}

// -----------------------------------------------------------------------------
// Codecs
// -----------------------------------------------------------------------------

namespace {

float quant_round_clamp(double v, double scale, int qmax, double & rq) {
    if (scale <= 0.0) {
        rq = 0.0;
        return 0.0f;
    }
    const double q = v / scale;
    double r = q >= 0.0 ? std::floor(q + 0.5) : std::ceil(q - 0.5);
    if (r > static_cast<double>(qmax)) {
        r = static_cast<double>(qmax);
    }
    if (r < -static_cast<double>(qmax)) {
        r = -static_cast<double>(qmax);
    }
    rq = r;
    return static_cast<float>(r * scale);
}

void fwht(std::vector<double> & a) {
    const size_t n = a.size();
    for (size_t len = 1; len < n; len <<= 1) {
        for (size_t base = 0; base < n; base += 2 * len) {
            for (size_t j = 0; j < len; ++j) {
                const double u = a[base + j];
                const double v = a[base + j + len];
                a[base + j] = u + v;
                a[base + j + len] = u - v;
            }
        }
    }
    const double inv = 1.0 / std::sqrt(static_cast<double>(n));
    for (double & v : a) {
        v *= inv;
    }
}

size_t next_pow2(size_t n) {
    size_t p = 1;
    while (p < n) {
        p <<= 1;
    }
    return p;
}

void jacobi_eigen(std::vector<double> & a, uint32_t n,
                  std::vector<double> & evals, std::vector<double> & evecs) {
    const size_t nn = static_cast<size_t>(n);
    evecs.assign(nn * nn, 0.0);
    for (size_t i = 0; i < nn; ++i) {
        evecs[i * nn + i] = 1.0;
    }
    for (int sweep = 0; sweep < 60; ++sweep) {
        double off = 0.0;
        for (size_t i = 0; i < nn; ++i) {
            for (size_t j = i + 1; j < nn; ++j) {
                const double v = a[i * nn + j];
                off += v * v;
            }
        }
        if (off <= 1e-26) {
            break;
        }
        for (size_t p = 0; p < nn; ++p) {
            for (size_t q = p + 1; q < nn; ++q) {
                const double apq = a[p * nn + q];
                if (std::fabs(apq) <= 1e-300) {
                    continue;
                }
                const double app = a[p * nn + p];
                const double aqq = a[q * nn + q];
                const double theta = (aqq - app) / (2.0 * apq);
                double t = 0.0;
                if (theta >= 0.0) {
                    t = 1.0 / (theta + std::sqrt(1.0 + theta * theta));
                } else {
                    t = -1.0 / (-theta + std::sqrt(1.0 + theta * theta));
                }
                const double c = 1.0 / std::sqrt(1.0 + t * t);
                const double s = t * c;
                for (size_t k = 0; k < nn; ++k) {
                    if (k == p || k == q) {
                        continue;
                    }
                    const double akp = a[k * nn + p];
                    const double akq = a[k * nn + q];
                    const double nkp = c * akp - s * akq;
                    const double nkq = s * akp + c * akq;
                    a[k * nn + p] = nkp;
                    a[p * nn + k] = nkp;
                    a[k * nn + q] = nkq;
                    a[q * nn + k] = nkq;
                }
                a[p * nn + p] = c * c * app - 2.0 * s * c * apq + s * s * aqq;
                a[q * nn + q] = s * s * app + 2.0 * s * c * apq + c * c * aqq;
                a[p * nn + q] = 0.0;
                a[q * nn + p] = 0.0;
                for (size_t k = 0; k < nn; ++k) {
                    const double vkp = evecs[k * nn + p];
                    const double vkq = evecs[k * nn + q];
                    evecs[k * nn + p] = c * vkp - s * vkq;
                    evecs[k * nn + q] = s * vkp + c * vkq;
                }
            }
        }
    }
    evals.resize(nn);
    for (size_t i = 0; i < nn; ++i) {
        evals[i] = a[i * nn + i];
    }
}

} // namespace

CodecResult codec_none(const KvTensor & keys) {
    CodecResult res;
    res.status = validate_tensor(keys, "keys");
    if (!res.status.ok()) {
        return res;
    }
    res.encoded_bytes = static_cast<uint64_t>(keys.elements()) * 4ull;
    res.reconstruction = keys;
    return res;
}

CodecResult codec_fp16(const KvTensor & keys) {
    CodecResult res;
    res.status = validate_tensor(keys, "keys");
    if (!res.status.ok()) {
        return res;
    }
    res.reconstruction = keys;
    res.reconstruction.data.resize(keys.data.size());
    for (size_t i = 0; i < keys.data.size(); ++i) {
        const uint16_t h = float_to_half_bits(keys.data[i]);
        res.reconstruction.data[i] = half_bits_to_float(h);
    }
    res.encoded_bytes = static_cast<uint64_t>(keys.elements()) * 2ull;
    return res;
}

CodecResult codec_naive_quant(const KvTensor & keys, uint32_t bits) {
    CodecResult res;
    res.status = validate_tensor(keys, "keys");
    if (!res.status.ok()) {
        return res;
    }
    if (bits != 4u && bits != 8u) {
        res.status = make_rejected("invalid-bits");
        return res;
    }
    const int qmax = bits == 8u ? 127 : 7;
    double max_abs = 0.0;
    for (float v : keys.data) {
        const double a = std::fabs(static_cast<double>(v));
        if (a > max_abs) {
            max_abs = a;
        }
    }
    const double scale = max_abs > 0.0 ? max_abs / static_cast<double>(qmax) : 0.0;
    res.reconstruction = keys;
    res.reconstruction.data.resize(keys.data.size());
    for (size_t i = 0; i < keys.data.size(); ++i) {
        double rq = 0.0;
        res.reconstruction.data[i] =
                quant_round_clamp(static_cast<double>(keys.data[i]), scale, qmax, rq);
    }
    const uint64_t elems = static_cast<uint64_t>(keys.elements());
    if (bits == 8u) {
        res.encoded_bytes = elems + 4ull;
    } else {
        res.encoded_bytes = (elems + 1ull) / 2ull + 4ull;
    }
    return res;
}

CodecResult codec_rotate_quant(const KvTensor & keys, uint32_t bits) {
    CodecResult res;
    res.status = validate_tensor(keys, "keys");
    if (!res.status.ok()) {
        return res;
    }
    if (bits != 4u && bits != 8u) {
        res.status = make_rejected("invalid-bits");
        return res;
    }
    if (keys.dim > (1u << 20)) {
        res.status = make_rejected("dim-too-large");
        return res;
    }
    const int qmax = bits == 8u ? 127 : 7;
    const size_t n = next_pow2(keys.dim);
    const size_t rows = static_cast<size_t>(keys.heads) * keys.tokens;
    res.reconstruction = keys;
    res.reconstruction.data.resize(keys.data.size());
    std::vector<double> a(n);
    for (size_t r = 0; r < rows; ++r) {
        const float * src = keys.data.data() + r * keys.dim;
        std::fill(a.begin(), a.end(), 0.0);
        for (uint32_t d = 0; d < keys.dim; ++d) {
            a[d] = static_cast<double>(src[d]);
        }
        fwht(a);
        double max_abs = 0.0;
        for (double v : a) {
            const double av = std::fabs(v);
            if (av > max_abs) {
                max_abs = av;
            }
        }
        const double scale = max_abs > 0.0 ? max_abs / static_cast<double>(qmax) : 0.0;
        for (size_t i = 0; i < n; ++i) {
            double rq = 0.0;
            const float q = quant_round_clamp(a[i], scale, qmax, rq);
            a[i] = static_cast<double>(q);
        }
        fwht(a);
        float * dst = res.reconstruction.data.data() + r * keys.dim;
        for (uint32_t d = 0; d < keys.dim; ++d) {
            dst[d] = static_cast<float>(a[d]);
        }
    }
    const uint64_t bytes_per_row =
            4ull + (static_cast<uint64_t>(n) * bits + 7ull) / 8ull;
    res.encoded_bytes = static_cast<uint64_t>(rows) * bytes_per_row;
    return res;
}

CodecResult codec_mps_truncation(const KvTensor & keys, uint32_t rank) {
    CodecResult res;
    res.status = validate_tensor(keys, "keys");
    if (!res.status.ok()) {
        return res;
    }
    if (rank == 0u) {
        res.status = make_rejected("invalid-rank");
        return res;
    }
    const uint32_t small_dim = std::min(keys.tokens, keys.dim);
    if (small_dim > 256u) {
        res.status = make_nodata("mps-matrix-too-large");
        return res;
    }
    const uint32_t r = std::min(rank, small_dim);
    res.reconstruction = keys;
    res.reconstruction.data.assign(keys.data.size(), 0.0f);
    const uint64_t per_head =
            8ull + static_cast<uint64_t>(r) *
                          (static_cast<uint64_t>(keys.tokens) + keys.dim) * 2ull;
    res.encoded_bytes = per_head * static_cast<uint64_t>(keys.heads);

    const uint32_t rows = keys.tokens;
    const uint32_t cols = keys.dim;
    const bool rows_le_cols = rows <= cols;
    const uint32_t gdim = rows_le_cols ? rows : cols;
    std::vector<double> mat(static_cast<size_t>(rows) * cols);
    std::vector<double> gram(static_cast<size_t>(gdim) * gdim);
    std::vector<double> evals, evecs;
    std::vector<double> recon(static_cast<size_t>(rows) * cols);

    for (uint32_t h = 0; h < keys.heads; ++h) {
        for (uint32_t t = 0; t < rows; ++t) {
            const float * krow = keys.row(h, t);
            for (uint32_t d = 0; d < cols; ++d) {
                mat[static_cast<size_t>(t) * cols + d] =
                        static_cast<double>(krow[d]);
            }
        }
        std::fill(gram.begin(), gram.end(), 0.0);
        if (rows_le_cols) {
            for (uint32_t i = 0; i < rows; ++i) {
                for (uint32_t j = 0; j < rows; ++j) {
                    double s = 0.0;
                    for (uint32_t d = 0; d < cols; ++d) {
                        s += mat[static_cast<size_t>(i) * cols + d] *
                             mat[static_cast<size_t>(j) * cols + d];
                    }
                    gram[static_cast<size_t>(i) * rows + j] = s;
                }
            }
        } else {
            for (uint32_t i = 0; i < cols; ++i) {
                for (uint32_t j = 0; j < cols; ++j) {
                    double s = 0.0;
                    for (uint32_t t = 0; t < rows; ++t) {
                        s += mat[static_cast<size_t>(t) * cols + i] *
                             mat[static_cast<size_t>(t) * cols + j];
                    }
                    gram[static_cast<size_t>(i) * cols + j] = s;
                }
            }
        }
        jacobi_eigen(gram, gdim, evals, evecs);
        std::vector<uint32_t> order(gdim);
        for (uint32_t i = 0; i < gdim; ++i) {
            order[i] = i;
        }
        std::sort(order.begin(), order.end(), [&evals](uint32_t a, uint32_t b) {
            if (evals[a] != evals[b]) {
                return evals[a] > evals[b];
            }
            return a < b;
        });
        std::fill(recon.begin(), recon.end(), 0.0);
        for (uint32_t rk = 0; rk < r; ++rk) {
            const uint32_t ei = order[rk];
            if (rows_le_cols) {
                // u = eigenvector length rows; contribution u * (A^T u)^T.
                std::vector<double> u(rows);
                for (uint32_t i = 0; i < rows; ++i) {
                    u[i] = evecs[static_cast<size_t>(i) * gdim + ei];
                }
                std::vector<double> w(cols, 0.0);
                for (uint32_t d = 0; d < cols; ++d) {
                    double s = 0.0;
                    for (uint32_t i = 0; i < rows; ++i) {
                        s += mat[static_cast<size_t>(i) * cols + d] * u[i];
                    }
                    w[d] = s;
                }
                for (uint32_t i = 0; i < rows; ++i) {
                    for (uint32_t d = 0; d < cols; ++d) {
                        recon[static_cast<size_t>(i) * cols + d] += u[i] * w[d];
                    }
                }
            } else {
                // w = eigenvector length cols; contribution (A w) * w^T.
                std::vector<double> w(cols);
                for (uint32_t d = 0; d < cols; ++d) {
                    w[d] = evecs[static_cast<size_t>(d) * gdim + ei];
                }
                std::vector<double> v(rows, 0.0);
                for (uint32_t i = 0; i < rows; ++i) {
                    double s = 0.0;
                    for (uint32_t d = 0; d < cols; ++d) {
                        s += mat[static_cast<size_t>(i) * cols + d] * w[d];
                    }
                    v[i] = s;
                }
                for (uint32_t i = 0; i < rows; ++i) {
                    for (uint32_t d = 0; d < cols; ++d) {
                        recon[static_cast<size_t>(i) * cols + d] += v[i] * w[d];
                    }
                }
            }
        }
        for (uint32_t t = 0; t < rows; ++t) {
            float * dst = res.reconstruction.row(h, t);
            for (uint32_t d = 0; d < cols; ++d) {
                dst[d] = static_cast<float>(
                        recon[static_cast<size_t>(t) * cols + d]);
            }
        }
    }
    return res;
}

// -----------------------------------------------------------------------------
// Registry
// -----------------------------------------------------------------------------

Status CodecRegistry::add(const CodecEntry & entry) {
    if (entry.id.empty() || !entry.callback) {
        return make_rejected("invalid-codec");
    }
    if (find(entry.id) != nullptr) {
        return make_rejected("duplicate-codec");
    }
    entries_.push_back(entry);
    return make_ok();
}

const CodecEntry * CodecRegistry::find(const std::string & id) const {
    for (const CodecEntry & e : entries_) {
        if (e.id == id) {
            return &e;
        }
    }
    return nullptr;
}

CodecRegistry make_baseline_registry() {
    CodecRegistry reg;
    auto add_entry = [&reg](const std::string & id, const std::string & family,
                            const std::string & desc, bool lossless,
                            CodecCallback cb) {
        CodecEntry e;
        e.id = id;
        e.family = family;
        e.description = desc;
        e.synthetic_baseline = true;
        e.lossless_control = lossless;
        e.callback = std::move(cb);
        (void)reg.add(e);
    };
    add_entry("none", "control", "lossless fp32 control", true,
              [](const KvTensor & k) { return codec_none(k); });
    add_entry("fp16", "fp16", "IEEE binary16 round-to-nearest-even", false,
              [](const KvTensor & k) { return codec_fp16(k); });
    add_entry("naive_int8", "int8", "per-tensor symmetric int8", false,
              [](const KvTensor & k) { return codec_naive_quant(k, 8u); });
    add_entry("naive_int4", "int4", "per-tensor symmetric int4", false,
              [](const KvTensor & k) { return codec_naive_quant(k, 4u); });
    add_entry("rotate_int8", "rotate-int8",
              "normalized Walsh-Hadamard rotation + per-row int8", false,
              [](const KvTensor & k) { return codec_rotate_quant(k, 8u); });
    add_entry("rotate_int4", "rotate-int4",
              "normalized Walsh-Hadamard rotation + per-row int4", false,
              [](const KvTensor & k) { return codec_rotate_quant(k, 4u); });
    add_entry("mps_rank2", "mps-truncation",
              "deterministic truncated SVD rank 2 (synthetic MPS proxy)", false,
              [](const KvTensor & k) { return codec_mps_truncation(k, 2u); });
    add_entry("mps_rank4", "mps-truncation",
              "deterministic truncated SVD rank 4 (synthetic MPS proxy)", false,
              [](const KvTensor & k) { return codec_mps_truncation(k, 4u); });
    return reg;
}

// -----------------------------------------------------------------------------
// Pareto analysis
// -----------------------------------------------------------------------------

ParetoAnalysis analyze_pareto(const std::vector<ParetoPoint> & points) {
    ParetoAnalysis out;
    const size_t n = points.size();
    if (n == 0) {
        return out;
    }
    std::vector<std::vector<bool>> dom(n, std::vector<bool>(n, false));
    for (size_t i = 0; i < n; ++i) {
        for (size_t j = 0; j < n; ++j) {
            if (i == j) {
                continue;
            }
            const bool no_worse = points[i].error <= points[j].error &&
                                  points[i].ratio >= points[j].ratio;
            const bool better = points[i].error < points[j].error ||
                                points[i].ratio > points[j].ratio;
            if (no_worse && better) {
                dom[i][j] = true;
            }
        }
    }
    std::vector<std::pair<std::string, std::string>> rels;
    std::vector<uint32_t> dominated_by(n, 0);
    for (size_t j = 0; j < n; ++j) {
        for (size_t i = 0; i < n; ++i) {
            if (dom[i][j]) {
                ++dominated_by[j];
                rels.emplace_back(points[i].id, points[j].id);
            }
        }
    }
    std::sort(rels.begin(), rels.end());
    for (const auto & p : rels) {
        out.dominance.push_back(DominanceRelation{p.first, p.second});
    }

    std::vector<uint32_t> prank(n, 0);
    uint32_t layer = 1;
    size_t assigned = 0;
    while (assigned < n) {
        std::vector<size_t> cur;
        for (size_t i = 0; i < n; ++i) {
            if (prank[i] != 0) {
                continue;
            }
            bool has_unassigned_dominator = false;
            for (size_t j = 0; j < n; ++j) {
                if (dom[j][i] && prank[j] == 0) {
                    has_unassigned_dominator = true;
                    break;
                }
            }
            if (!has_unassigned_dominator) {
                cur.push_back(i);
            }
        }
        if (cur.empty()) {
            for (size_t i = 0; i < n; ++i) {
                if (prank[i] == 0) {
                    cur.push_back(i);
                }
            }
        }
        for (size_t i : cur) {
            prank[i] = layer;
        }
        assigned += cur.size();
        ++layer;
    }

    std::vector<size_t> order(n);
    for (size_t i = 0; i < n; ++i) {
        order[i] = i;
    }
    std::sort(order.begin(), order.end(), [&points](size_t a, size_t b) {
        if (points[a].error != points[b].error) {
            return points[a].error < points[b].error;
        }
        if (points[a].ratio != points[b].ratio) {
            return points[a].ratio > points[b].ratio;
        }
        return points[a].id < points[b].id;
    });
    for (size_t pos = 0; pos < n; ++pos) {
        const size_t i = order[pos];
        ParetoRankEntry e;
        e.id = points[i].id;
        e.error_rank = static_cast<uint32_t>(pos + 1u);
        e.pareto_rank = prank[i];
        e.on_frontier = dominated_by[i] == 0;
        e.dominated_by = dominated_by[i];
        if (e.on_frontier) {
            out.frontier_ids.push_back(e.id);
        }
        out.ranking.push_back(e);
    }
    return out;
}

// -----------------------------------------------------------------------------
// Canonical JSON / receipts
// -----------------------------------------------------------------------------

std::string metrics_canonical_json(const CodecMetrics & metrics) {
    std::ostringstream os;
    os << "{\"tensor\":{"
       << "\"defined\":" << json_bool(metrics.tensor.defined)
       << ",\"relative_frobenius\":" << fmt_double(metrics.tensor.relative_frobenius)
       << ",\"mae\":" << fmt_double(metrics.tensor.mae)
       << ",\"cosine_similarity\":" << fmt_double(metrics.tensor.cosine_similarity)
       << ",\"max_abs\":" << fmt_double(metrics.tensor.max_abs)
       << "},\"attention\":{"
       << "\"defined\":" << json_bool(metrics.attention.defined)
       << ",\"heads\":" << metrics.attention.heads
       << ",\"queries\":" << metrics.attention.queries
       << ",\"tokens\":" << metrics.attention.tokens
       << ",\"top_k\":" << metrics.attention.top_k
       << ",\"logit_mae\":" << fmt_double(metrics.attention.logit_mae)
       << ",\"logit_max_abs\":" << fmt_double(metrics.attention.logit_max_abs)
       << ",\"logit_rel_frobenius\":"
       << fmt_double(metrics.attention.logit_rel_frobenius)
       << ",\"softmax_kl\":" << fmt_double(metrics.attention.softmax_kl)
       << ",\"softmax_js\":" << fmt_double(metrics.attention.softmax_js)
       << ",\"topk_overlap\":" << fmt_double(metrics.attention.topk_overlap)
       << ",\"topk_retention\":" << fmt_double(metrics.attention.topk_retention)
       << "},\"needle\":{"
       << "\"defined\":" << json_bool(metrics.needle.defined)
       << ",\"status\":" << json_string(metrics.needle.status.token())
       << ",\"total\":" << metrics.needle.total
       << ",\"hits\":" << metrics.needle.hits
       << ",\"recall\":" << fmt_double(metrics.needle.recall)
       << ",\"mean_mass_ratio\":" << fmt_double(metrics.needle.mean_mass_ratio)
       << "},\"raw_bytes\":" << metrics.raw_bytes
       << ",\"encoded_bytes\":" << metrics.encoded_bytes
       << ",\"compression_ratio\":" << fmt_double(metrics.compression_ratio)
       << "}";
    return os.str();
}

std::string metrics_sha256(const CodecMetrics & metrics) {
    return sha256_hex(metrics_canonical_json(metrics));
}

std::string report_canonical_json(const EvalReport & report) {
    std::ostringstream os;
    os << "{\"schema\":\"kvqe-receipt-v1\""
       << ",\"module\":" << json_string(module_version())
       << ",\"execution_class\":" << json_string(report.execution_class)
       << ",\"scope\":" << json_string(report.scope)
       << ",\"status\":" << json_string(report.status.token())
       << ",\"fixture_label\":" << json_string(report.fixture_label)
       << ",\"keys_sha256\":" << json_string(report.keys_sha256)
       << ",\"queries_sha256\":" << json_string(report.queries_sha256)
       << ",\"control_id\":" << json_string(report.control_id)
       << ",\"control_defined\":" << json_bool(report.control_defined)
       << ",\"control_matched\":" << json_bool(report.control_matched)
       << ",\"rows\":[";
    for (size_t i = 0; i < report.rows.size(); ++i) {
        const CodecEvalRow & row = report.rows[i];
        if (i > 0) {
            os << ",";
        }
        os << "{\"codec_id\":" << json_string(row.codec_id)
           << ",\"family\":" << json_string(row.family)
           << ",\"synthetic_baseline\":" << json_bool(row.synthetic_baseline)
           << ",\"is_control\":" << json_bool(row.is_control)
           << ",\"status\":" << json_string(row.status.token())
           << ",\"metrics_sha256\":" << json_string(row.metrics_sha256)
           << ",\"metrics\":" << metrics_canonical_json(row.metrics) << "}";
    }
    os << "],\"pareto\":{\"frontier_ids\":[";
    for (size_t i = 0; i < report.pareto.frontier_ids.size(); ++i) {
        if (i > 0) {
            os << ",";
        }
        os << json_string(report.pareto.frontier_ids[i]);
    }
    os << "],\"dominance\":[";
    for (size_t i = 0; i < report.pareto.dominance.size(); ++i) {
        if (i > 0) {
            os << ",";
        }
        os << "{\"dominator\":"
           << json_string(report.pareto.dominance[i].dominator)
           << ",\"dominated\":"
           << json_string(report.pareto.dominance[i].dominated) << "}";
    }
    os << "],\"ranking\":[";
    for (size_t i = 0; i < report.pareto.ranking.size(); ++i) {
        const ParetoRankEntry & e = report.pareto.ranking[i];
        if (i > 0) {
            os << ",";
        }
        os << "{\"id\":" << json_string(e.id)
           << ",\"error_rank\":" << e.error_rank
           << ",\"pareto_rank\":" << e.pareto_rank
           << ",\"on_frontier\":" << json_bool(e.on_frontier)
           << ",\"dominated_by\":" << e.dominated_by << "}";
    }
    os << "]}}";
    return os.str();
}

std::string report_seal_sha256(const EvalReport & report) {
    return sha256_hex(report_canonical_json(report));
}

bool verify_report_seal(const EvalReport & report) {
    if (report.receipt_sha256.empty()) {
        return false;
    }
    const std::string canonical = report_canonical_json(report);
    if (sha256_hex(canonical) != report.receipt_sha256) {
        return false;
    }
    if (!report.receipt_json.empty() && report.receipt_json != canonical) {
        return false;
    }
    return true;
}

// -----------------------------------------------------------------------------
// Evaluator
// -----------------------------------------------------------------------------

EvalReport evaluate_kv_compression(const EvalRequest & request,
                                   const CodecRegistry & registry) {
    EvalReport report;
    report.execution_class = execution_class();
    report.scope = scope_note();
    report.fixture_label = request.fixture_label.empty()
                                   ? std::string("UNLABELLED")
                                   : request.fixture_label;
    report.control_id = request.config.control_id;

    Status st = validate_tensor(request.keys, "keys");
    if (!st.ok()) {
        report.status = st;
        return report;
    }
    st = validate_tensor(request.queries, "queries");
    if (!st.ok()) {
        report.status = st;
        return report;
    }
    st = validate_queries_keys(request.queries, request.keys);
    if (!st.ok()) {
        report.status = st;
        return report;
    }
    if (request.config.top_k == 0u ||
        request.config.top_k > request.keys.tokens) {
        report.status = make_rejected("invalid-topk");
        return report;
    }
    if (!std::isfinite(request.config.control_max_relative_frobenius) ||
        request.config.control_max_relative_frobenius < 0.0 ||
        !std::isfinite(request.config.control_ratio_tolerance) ||
        request.config.control_ratio_tolerance < 0.0) {
        report.status = make_rejected("invalid-eval-config");
        return report;
    }

    std::vector<const CodecEntry *> selected;
    if (request.codec_ids.empty()) {
        for (const CodecEntry & e : registry.entries()) {
            selected.push_back(&e);
        }
    } else {
        for (const std::string & id : request.codec_ids) {
            for (const CodecEntry * p : selected) {
                if (p->id == id) {
                    report.status = make_rejected("duplicate-codec-id");
                    return report;
                }
            }
            const CodecEntry * e = registry.find(id);
            if (e == nullptr) {
                report.status = make_nodata("codec-not-found:" + id);
                return report;
            }
            selected.push_back(e);
        }
    }
    const bool require_control = request.config.require_matched_control;
    const CodecEntry * control_entry = nullptr;
    if (require_control) {
        control_entry = registry.find(request.config.control_id);
        if (control_entry == nullptr) {
            report.status = make_nodata("missing-control");
            return report;
        }
        bool present = false;
        for (const CodecEntry * p : selected) {
            if (p->id == request.config.control_id) {
                present = true;
                break;
            }
        }
        if (!present) {
            selected.insert(selected.begin(), control_entry);
        }
    }
    if (selected.empty()) {
        report.status = make_nodata("no-codecs");
        return report;
    }

    report.keys_sha256 = tensor_sha256(request.keys);
    report.queries_sha256 = tensor_sha256(request.queries);
    const uint64_t raw_bytes =
            static_cast<uint64_t>(request.keys.elements()) * 4ull;

    for (const CodecEntry * entry : selected) {
        CodecEvalRow row;
        row.codec_id = entry->id;
        row.family = entry->family;
        row.synthetic_baseline = entry->synthetic_baseline;
        row.is_control = entry->id == request.config.control_id;
        CodecResult res;
        try {
            res = entry->callback(request.keys);
        } catch (...) {
            row.status = make_rejected("codec-exception");
            row.metrics.raw_bytes = raw_bytes;
            row.metrics_sha256 = metrics_sha256(row.metrics);
            report.rows.push_back(row);
            continue;
        }
        if (!res.status.ok()) {
            row.status = res.status;
            row.metrics.raw_bytes = raw_bytes;
            row.metrics_sha256 = metrics_sha256(row.metrics);
            report.rows.push_back(row);
            continue;
        }
        if (res.encoded_bytes == 0ull) {
            row.status = make_rejected("codec-bytes-zero");
            row.metrics.raw_bytes = raw_bytes;
            row.metrics_sha256 = metrics_sha256(row.metrics);
            report.rows.push_back(row);
            continue;
        }
        if (res.reconstruction.heads != request.keys.heads ||
            res.reconstruction.tokens != request.keys.tokens ||
            res.reconstruction.dim != request.keys.dim ||
            !res.reconstruction.shape_consistent()) {
            row.status = make_rejected("shape-mismatch:codec-output");
            row.metrics.raw_bytes = raw_bytes;
            row.metrics_sha256 = metrics_sha256(row.metrics);
            report.rows.push_back(row);
            continue;
        }
        bool rec_finite = true;
        for (float v : res.reconstruction.data) {
            if (!std::isfinite(v)) {
                rec_finite = false;
                break;
            }
        }
        if (!rec_finite) {
            row.status = make_rejected("codec-nonfinite");
            row.metrics.raw_bytes = raw_bytes;
            row.metrics_sha256 = metrics_sha256(row.metrics);
            report.rows.push_back(row);
            continue;
        }
        TensorQuality tq;
        st = compute_tensor_quality(request.keys, res.reconstruction, tq);
        if (!st.ok()) {
            row.status = st;
            row.metrics.raw_bytes = raw_bytes;
            row.metrics_sha256 = metrics_sha256(row.metrics);
            report.rows.push_back(row);
            continue;
        }
        AttentionQuality aq;
        st = compute_attention_quality(request.queries, request.keys,
                                       res.reconstruction, request.config.top_k, aq);
        if (!st.ok()) {
            row.status = st;
            row.metrics.raw_bytes = raw_bytes;
            row.metrics_sha256 = metrics_sha256(row.metrics);
            report.rows.push_back(row);
            continue;
        }
        NeedleQuality nq;
        st = compute_needle_quality(request.queries, request.keys,
                                    res.reconstruction, request.needles, nq);
        if (!st.ok()) {
            row.status = st;
            row.metrics.raw_bytes = raw_bytes;
            row.metrics_sha256 = metrics_sha256(row.metrics);
            report.rows.push_back(row);
            continue;
        }
        row.metrics.tensor = tq;
        row.metrics.attention = aq;
        row.metrics.needle = nq;
        row.metrics.raw_bytes = raw_bytes;
        row.metrics.encoded_bytes = res.encoded_bytes;
        row.metrics.compression_ratio =
                static_cast<double>(raw_bytes) /
                static_cast<double>(res.encoded_bytes);
        if (!std::isfinite(row.metrics.compression_ratio)) {
            row.status = make_rejected("nonfinite-ratio");
            row.metrics_sha256 = metrics_sha256(row.metrics);
            report.rows.push_back(row);
            continue;
        }
        row.metrics_sha256 = metrics_sha256(row.metrics);
        row.status = make_ok();
        report.rows.push_back(row);
    }

    Status overall = make_ok();
    for (const CodecEvalRow & row : report.rows) {
        if (row.status.code == StatusCode::Rejected) {
            overall = make_rejected("codec:" + row.codec_id + ":" + row.status.reason);
            break;
        }
    }
    if (overall.ok()) {
        for (const CodecEvalRow & row : report.rows) {
            if (row.status.code == StatusCode::NoData) {
                overall = make_nodata("codec:" + row.codec_id + ":" + row.status.reason);
                break;
            }
        }
    }
    const CodecEvalRow * control_row = nullptr;
    for (const CodecEvalRow & row : report.rows) {
        if (row.codec_id == request.config.control_id) {
            control_row = &row;
            break;
        }
    }
    if (require_control) {
        if (control_row == nullptr) {
            if (overall.ok()) {
                overall = make_nodata("missing-control");
            }
            report.control_defined = false;
            report.control_matched = false;
        } else {
            report.control_defined = true;
            if (!control_row->status.ok()) {
                report.control_matched = false;
                if (overall.ok()) {
                    overall = control_row->status;
                }
            } else {
                const bool err_ok =
                        control_row->metrics.tensor.relative_frobenius <=
                        request.config.control_max_relative_frobenius;
                const bool ratio_ok =
                        std::fabs(control_row->metrics.compression_ratio - 1.0) <=
                        request.config.control_ratio_tolerance;
                if (!err_ok) {
                    report.control_matched = false;
                    if (overall.ok()) {
                        overall = make_rejected("control-not-lossless");
                    }
                } else if (!ratio_ok) {
                    report.control_matched = false;
                    if (overall.ok()) {
                        overall = make_rejected("control-ratio-mismatch");
                    }
                } else {
                    report.control_matched = true;
                }
            }
        }
    } else if (control_row != nullptr) {
        report.control_defined = true;
        report.control_matched = control_row->status.ok();
    }

    std::vector<ParetoPoint> points;
    for (const CodecEvalRow & row : report.rows) {
        if (!row.status.ok()) {
            continue;
        }
        ParetoPoint p;
        p.id = row.codec_id;
        p.error = row.metrics.tensor.relative_frobenius;
        p.ratio = row.metrics.compression_ratio;
        points.push_back(p);
    }
    report.pareto = analyze_pareto(points);
    if (overall.ok() && points.empty()) {
        overall = make_nodata("no-valid-codecs");
    }
    report.status = overall;
    report.receipt_json = report_canonical_json(report);
    report.receipt_sha256 = sha256_hex(report.receipt_json);
    return report;
}

EvalReport evaluate_fixture(const KvFixture & fixture,
                            const CodecRegistry & registry,
                            const EvalConfig & config) {
    EvalRequest req;
    req.keys = fixture.keys;
    req.queries = fixture.queries;
    req.needles = fixture.needles;
    req.fixture_label = fixture.fixture_label;
    req.config = config;
    return evaluate_kv_compression(req, registry);
}

// -----------------------------------------------------------------------------
// Bounded snapshot reader / writer
// -----------------------------------------------------------------------------

std::vector<uint8_t> serialize_kv_snapshot(const KvTensor & keys,
                                           const KvTensor & queries,
                                           Status * status) {
    Status local = make_ok();
    Status st = validate_tensor(keys, "keys");
    if (st.ok()) {
        st = validate_tensor(queries, "queries");
    }
    if (st.ok()) {
        st = validate_queries_keys(queries, keys);
    }
    if (!st.ok()) {
        if (status != nullptr) {
            *status = st;
        }
        return {};
    }
    const uint64_t ke = static_cast<uint64_t>(keys.elements());
    const uint64_t qe = static_cast<uint64_t>(queries.elements());
    if (ke > (std::numeric_limits<uint64_t>::max() / 4ull) ||
        qe > (std::numeric_limits<uint64_t>::max() / 4ull)) {
        if (status != nullptr) {
            *status = make_nodata("snapshot-too-large");
        }
        return {};
    }
    const uint64_t payload = (ke + qe) * 4ull;
    if (payload > (std::numeric_limits<size_t>::max() - kSnapshotHeaderBytes)) {
        if (status != nullptr) {
            *status = make_nodata("snapshot-too-large");
        }
        return {};
    }
    std::vector<uint8_t> out(kSnapshotHeaderBytes +
                                     static_cast<size_t>(payload),
                             0u);
    std::memcpy(out.data(), "KVQN", 4);
    put_u16_le(out.data() + 4, 1u);
    put_u16_le(out.data() + 6, 0u);
    put_u32_le(out.data() + 8, keys.heads);
    put_u32_le(out.data() + 12, keys.tokens);
    put_u32_le(out.data() + 16, keys.dim);
    put_u32_le(out.data() + 20, queries.tokens);
    put_u64_le(out.data() + 24, payload);
    size_t pos = kSnapshotHeaderBytes;
    for (float v : keys.data) {
        put_u32_le(out.data() + pos, float_to_bits(v));
        pos += 4;
    }
    for (float v : queries.data) {
        put_u32_le(out.data() + pos, float_to_bits(v));
        pos += 4;
    }
    uint64_t h = 1469598103934665603ULL;
    h = fnv1a64_update(h, out.data(), 32);
    h = fnv1a64_update(h, out.data() + kSnapshotHeaderBytes,
                       static_cast<size_t>(payload));
    put_u64_le(out.data() + 32, h);
    if (status != nullptr) {
        *status = local;
    }
    return out;
}

SnapshotResult parse_kv_snapshot(const uint8_t * data, size_t len,
                                 const SnapshotLoadLimits & limits,
                                 const std::string & source) {
    SnapshotResult res;
    if (data == nullptr || len < kSnapshotHeaderBytes) {
        res.status = make_nodata("malformed-snapshot");
        return res;
    }
    if (std::memcmp(data, "KVQN", 4) != 0) {
        res.status = make_nodata("malformed-snapshot");
        return res;
    }
    const uint16_t version = get_u16_le(data + 4);
    const uint16_t flags = get_u16_le(data + 6);
    if (version != 1u || flags != 0u) {
        res.status = make_nodata("malformed-snapshot");
        return res;
    }
    const uint32_t heads = get_u32_le(data + 8);
    const uint32_t tokens = get_u32_le(data + 12);
    const uint32_t dim = get_u32_le(data + 16);
    const uint32_t qcount = get_u32_le(data + 20);
    const uint64_t payload_bytes = get_u64_le(data + 24);
    if (heads == 0u || tokens == 0u || dim == 0u || qcount == 0u) {
        res.status = make_rejected("shape-mismatch:snapshot-dims");
        return res;
    }
    if (heads > limits.max_heads || tokens > limits.max_tokens ||
        qcount > limits.max_queries || dim > limits.max_dim) {
        res.status = make_nodata("snapshot-too-large");
        return res;
    }
    const uint64_t key_elems =
            static_cast<uint64_t>(heads) * tokens * dim;
    const uint64_t qry_elems =
            static_cast<uint64_t>(heads) * qcount * dim;
    if (key_elems > limits.max_elements ||
        qry_elems > limits.max_elements ||
        key_elems > limits.max_elements - qry_elems) {
        res.status = make_nodata("snapshot-too-large");
        return res;
    }
    const uint64_t expected_payload = (key_elems + qry_elems) * 4ull;
    if (payload_bytes != expected_payload) {
        res.status = make_nodata("malformed-snapshot");
        return res;
    }
    if (payload_bytes > std::numeric_limits<size_t>::max() -
                                kSnapshotHeaderBytes) {
        res.status = make_nodata("snapshot-too-large");
        return res;
    }
    const size_t expected_total =
            kSnapshotHeaderBytes + static_cast<size_t>(payload_bytes);
    if (expected_total > limits.max_file_bytes) {
        res.status = make_nodata("snapshot-too-large");
        return res;
    }
    if (len < expected_total) {
        res.status = make_nodata("truncated-snapshot");
        return res;
    }
    if (len != expected_total) {
        res.status = make_nodata("malformed-snapshot");
        return res;
    }
    uint64_t h = 1469598103934665603ULL;
    h = fnv1a64_update(h, data, 32);
    h = fnv1a64_update(h, data + kSnapshotHeaderBytes,
                       static_cast<size_t>(payload_bytes));
    const uint64_t stored = get_u64_le(data + 32);
    if (h != stored) {
        res.status = make_rejected("tamper-snapshot-checksum");
        return res;
    }
    KvTensor keys;
    keys.heads = heads;
    keys.tokens = tokens;
    keys.dim = dim;
    keys.data.resize(static_cast<size_t>(key_elems));
    KvTensor queries;
    queries.heads = heads;
    queries.tokens = qcount;
    queries.dim = dim;
    queries.data.resize(static_cast<size_t>(qry_elems));
    size_t pos = kSnapshotHeaderBytes;
    for (size_t i = 0; i < keys.data.size(); ++i) {
        keys.data[i] = bits_to_float(get_u32_le(data + pos));
        pos += 4;
    }
    for (size_t i = 0; i < queries.data.size(); ++i) {
        queries.data[i] = bits_to_float(get_u32_le(data + pos));
        pos += 4;
    }
    for (float v : keys.data) {
        if (!std::isfinite(v)) {
            res.status = make_rejected("nonfinite-input:snapshot");
            return res;
        }
    }
    for (float v : queries.data) {
        if (!std::isfinite(v)) {
            res.status = make_rejected("nonfinite-input:snapshot");
            return res;
        }
    }
    res.snapshot.keys = std::move(keys);
    res.snapshot.queries = std::move(queries);
    res.snapshot.source = source;
    res.snapshot.file_bytes = static_cast<uint64_t>(len);
    res.snapshot.snapshot_sha256 = sha256_hex(data, len);
    res.status = make_ok();
    return res;
}

SnapshotResult load_kv_snapshot_file(const std::string & path,
                                     const SnapshotLoadLimits & limits) {
    SnapshotResult res;
    if (path.empty()) {
        res.status = make_nodata("file-missing");
        return res;
    }
    std::ifstream in(path, std::ios::binary);
    if (!in.is_open()) {
        res.status = make_nodata("file-missing");
        return res;
    }
    in.seekg(0, std::ios::end);
    const std::streamoff end = in.tellg();
    if (end < 0) {
        res.status = make_nodata("file-unreadable");
        return res;
    }
    const uint64_t size = static_cast<uint64_t>(end);
    if (size > limits.max_file_bytes) {
        res.status = make_nodata("file-too-large");
        return res;
    }
    if (size == 0ull) {
        res.status = make_nodata("malformed-snapshot");
        return res;
    }
    in.seekg(0, std::ios::beg);
    std::vector<uint8_t> bytes(static_cast<size_t>(size));
    if (!in.read(reinterpret_cast<char *>(bytes.data()),
                 static_cast<std::streamsize>(size))) {
        res.status = make_nodata("file-unreadable");
        return res;
    }
    res = parse_kv_snapshot(bytes.data(), bytes.size(), limits, path);
    if (res.status.ok()) {
        res.snapshot.source = path;
        res.snapshot.file_bytes = size;
    }
    return res;
}

SnapshotResult load_kv_snapshot_from_env(
        const std::string & env_name,
        const SnapshotLoadLimits & limits) {
    SnapshotResult res;
    if (env_name.empty()) {
        res.status = make_nodata("env-missing");
        return res;
    }
    const char * env = std::getenv(env_name.c_str());
    if (env == nullptr || env[0] == '\0') {
        res.status = make_nodata("env-missing");
        return res;
    }
    res = load_kv_snapshot_file(std::string(env), limits);
    if (res.status.ok()) {
        res.snapshot.source = "env:" + env_name + ":" + std::string(env);
    }
    return res;
}

} // namespace kvqe
} // namespace cyber_llama
