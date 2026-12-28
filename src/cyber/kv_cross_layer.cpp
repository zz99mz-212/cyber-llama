// Clean-room classical cross-layer / cross-head predictive KV codec.
//
// Deterministic C++17 CPU numerical code: bounded affine low-rank layer
// predictors fitted by a symmetric Jacobi eigen-basis plus a Cholesky ridge
// solve, adaptive shared/per-head scope and rank selection on a deterministic
// holdout, per-block scalar quantization of the residual, and a self-describing
// fail-closed wire format with FNV-1a checksum and SHA-256 digest.
//
// No quantum algorithm, quantum speedup, or hardware claim is made.

#include "cyber_llama/kv_cross_layer.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

namespace cyber_llama {
namespace kvx {

const char * kvx_status_reason(KvxStatus status) {
    switch (status) {
        case KvxStatus::Ok:                       return "OK";
        case KvxStatus::InvalidArgument:          return "NODATA:invalid-argument";
        case KvxStatus::ConfigInvalid:            return "NODATA:invalid-config";
        case KvxStatus::NonFiniteInput:           return "NODATA:non-finite-input";
        case KvxStatus::ShapeMismatch:            return "NODATA:shape-mismatch";
        case KvxStatus::SizeOverflow:             return "RED:size-overflow";
        case KvxStatus::ErrorBudgetUnsatisfiable: return "RED:error-budget-unsatisfiable";
        case KvxStatus::TruncatedWire:            return "RED:truncated-wire";
        case KvxStatus::BadMagic:                 return "RED:bad-magic";
        case KvxStatus::UnsupportedVersion:       return "RED:unsupported-version";
        case KvxStatus::ChecksumMismatch:         return "RED:checksum-mismatch";
        case KvxStatus::DigestMismatch:           return "RED:digest-mismatch";
        case KvxStatus::MalformedPayload:         return "RED:malformed-payload";
        case KvxStatus::NonFiniteDecoded:         return "RED:non-finite-decoded";
    }
    return "RED:unknown-status";
}

namespace {

// --- wire constants ----------------------------------------------------------

constexpr uint8_t  kFlagRotated   = 1u << 0;
constexpr uint8_t  kFlagPredictor = 1u << 1;
constexpr uint8_t  kFlagRaw       = 1u << 2;
constexpr uint8_t  kKnownFlags    = kFlagRotated | kFlagPredictor | kFlagRaw;

constexpr uint8_t kScopeNone   = 0;
constexpr uint8_t kScopeShared = 1;
constexpr uint8_t kScopeHead   = 2;

constexpr uint8_t kHeadQuant     = 0;
constexpr uint8_t kHeadPredictor = 1;
constexpr uint8_t kHeadRaw       = 2;

constexpr uint64_t kFnvOffsetBasis = 14695981039346656037ULL;
constexpr uint64_t kFnvPrime       = 1099511628211ULL;

constexpr double kRidgeFloor = 1e-9;
constexpr double kInf        = std::numeric_limits<double>::infinity();

// Predictor fitting is bounded: a dense Jacobi eigen-solve is O(dim^3) and the
// covariance pass is O(rows * dim^2). Problems above the op budget keep the
// independent layer codec instead of running unbounded work.
constexpr uint64_t kMaxPredictorOps = 2000000000ULL;

// --- little-endian helpers ---------------------------------------------------

void push_u16(std::vector<uint8_t> & b, uint16_t v) {
    b.push_back(static_cast<uint8_t>(v & 0xFFu));
    b.push_back(static_cast<uint8_t>((v >> 8) & 0xFFu));
}

void push_u32(std::vector<uint8_t> & b, uint32_t v) {
    b.push_back(static_cast<uint8_t>(v & 0xFFu));
    b.push_back(static_cast<uint8_t>((v >> 8) & 0xFFu));
    b.push_back(static_cast<uint8_t>((v >> 16) & 0xFFu));
    b.push_back(static_cast<uint8_t>((v >> 24) & 0xFFu));
}

void push_f32(std::vector<uint8_t> & b, float f) {
    uint32_t bits = 0;
    static_assert(sizeof(bits) == sizeof(f), "float must be 32-bit");
    std::memcpy(&bits, &f, sizeof(bits));
    push_u32(b, bits);
}

uint16_t read_u16(const uint8_t * p) {
    return static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8);
}

uint32_t read_u32(const uint8_t * p) {
    return static_cast<uint32_t>(p[0]) |
           (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) |
           (static_cast<uint32_t>(p[3]) << 24);
}

uint64_t read_u64(const uint8_t * p) {
    uint64_t v = 0;
    for (int i = 0; i < 8; ++i) v |= static_cast<uint64_t>(p[i]) << (8 * i);
    return v;
}

void write_u32(uint8_t * p, uint32_t v) {
    for (int i = 0; i < 4; ++i) p[i] = static_cast<uint8_t>((v >> (8 * i)) & 0xFFu);
}

void write_u64(uint8_t * p, uint64_t v) {
    for (int i = 0; i < 8; ++i) p[i] = static_cast<uint8_t>((v >> (8 * i)) & 0xFFu);
}

float read_f32(const uint8_t * p) {
    const uint32_t bits = read_u32(p);
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

// --- checked arithmetic ------------------------------------------------------

bool checked_mul(uint64_t a, uint64_t b, uint64_t & out) {
    if (a != 0 && b > std::numeric_limits<uint64_t>::max() / a) return false;
    out = a * b;
    return true;
}

bool compute_elements(uint32_t layers, uint32_t heads, uint32_t tokens, uint32_t dim,
                      uint64_t & out) {
    uint64_t v = layers;
    if (!checked_mul(v, heads, v)) return false;
    if (!checked_mul(v, tokens, v)) return false;
    if (!checked_mul(v, dim, v)) return false;
    out = v;
    return true;
}

uint64_t ceil_div(uint64_t n, uint64_t d) { return d == 0 ? 0 : (n + d - 1) / d; }

bool is_pow2(uint32_t v) { return v != 0 && (v & (v - 1)) == 0; }

// --- checksum ----------------------------------------------------------------

uint64_t fnv1a64(uint64_t seed, const uint8_t * data, size_t len) {
    uint64_t h = seed;
    for (size_t i = 0; i < len; ++i) {
        h ^= static_cast<uint64_t>(data[i]);
        h *= kFnvPrime;
    }
    return h;
}

// --- SHA-256 (FIPS 180-4), self-contained -------------------------------------

uint32_t rotr32(uint32_t x, int n) { return (x >> n) | (x << (32 - n)); }

void sha256_compress(uint32_t h[8], const uint8_t block[64]) {
    static const uint32_t K[64] = {
        0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u,
        0x923f82a4u, 0xab1c5ed5u, 0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u,
        0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u, 0xe49b69c1u, 0xefbe4786u,
        0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
        0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u,
        0x06ca6351u, 0x14292967u, 0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u,
        0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u, 0xa2bfe8a1u, 0xa81a664bu,
        0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
        0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au,
        0x5b9cca4fu, 0x682e6ff3u, 0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u,
        0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u,
    };

    uint32_t w[64];
    for (int i = 0; i < 16; ++i) {
        w[i] = (static_cast<uint32_t>(block[4 * i]) << 24) |
               (static_cast<uint32_t>(block[4 * i + 1]) << 16) |
               (static_cast<uint32_t>(block[4 * i + 2]) << 8) |
               static_cast<uint32_t>(block[4 * i + 3]);
    }
    for (int i = 16; i < 64; ++i) {
        const uint32_t s0 = rotr32(w[i - 15], 7) ^ rotr32(w[i - 15], 18) ^ (w[i - 15] >> 3);
        const uint32_t s1 = rotr32(w[i - 2], 17) ^ rotr32(w[i - 2], 19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }

    uint32_t a = h[0], b = h[1], c = h[2], d = h[3];
    uint32_t e = h[4], f = h[5], g = h[6], hh = h[7];
    for (int i = 0; i < 64; ++i) {
        const uint32_t s1 = rotr32(e, 6) ^ rotr32(e, 11) ^ rotr32(e, 25);
        const uint32_t ch = (e & f) ^ (~e & g);
        const uint32_t t1 = hh + s1 + ch + K[i] + w[i];
        const uint32_t s0 = rotr32(a, 2) ^ rotr32(a, 13) ^ rotr32(a, 22);
        const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        const uint32_t t2 = s0 + maj;
        hh = g; g = f; f = e; e = d + t1;
        d = c; c = b; b = a; a = t1 + t2;
    }
    h[0] += a; h[1] += b; h[2] += c; h[3] += d;
    h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
}

struct Sha256 {
    uint32_t h[8];
    uint8_t  buf[64];
    size_t   buf_len;
    uint64_t total;

    void init() {
        static const uint32_t iv[8] = {
            0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
            0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u,
        };
        for (int i = 0; i < 8; ++i) h[i] = iv[i];
        buf_len = 0;
        total = 0;
    }

    void update(const uint8_t * data, size_t len) {
        total += len;
        while (len > 0) {
            const size_t take = std::min(len, size_t(64) - buf_len);
            std::memcpy(buf + buf_len, data, take);
            buf_len += take;
            data += take;
            len -= take;
            if (buf_len == 64) {
                sha256_compress(h, buf);
                buf_len = 0;
            }
        }
    }

    std::array<uint8_t, 32> final() {
        const uint64_t bits = total * 8;
        const uint8_t pad = 0x80;
        const uint8_t zero = 0;
        update(&pad, 1);
        while (buf_len != 56) update(&zero, 1);
        uint8_t lenbuf[8];
        for (int i = 0; i < 8; ++i) lenbuf[7 - i] = static_cast<uint8_t>((bits >> (8 * i)) & 0xFFu);
        update(lenbuf, 8);

        std::array<uint8_t, 32> out{};
        for (int i = 0; i < 8; ++i) {
            for (int j = 0; j < 4; ++j) {
                out[4 * i + j] = static_cast<uint8_t>((h[i] >> (24 - 8 * j)) & 0xFFu);
            }
        }
        return out;
    }
};

std::array<uint8_t, 32> sha256_bytes(const uint8_t * data, size_t len) {
    Sha256 s;
    s.init();
    s.update(data, len);
    return s.final();
}

// --- Hadamard rotation -------------------------------------------------------

// In-place fast Walsh-Hadamard transform. `a.size()` must be a power of two.
void wht(std::vector<double> & a) {
    const size_t n = a.size();
    for (size_t half = 1; half < n; half <<= 1) {
        for (size_t i = 0; i < n; i += half << 1) {
            for (size_t j = i; j < i + half; ++j) {
                const double x = a[j];
                const double y = a[j + half];
                a[j] = x + y;
                a[j + half] = x - y;
            }
        }
    }
}

// --- quantizer ---------------------------------------------------------------

uint32_t max_code(uint32_t bits) { return (1u << (bits - 1)) - 1u; }

void pack_codes(std::vector<uint8_t> & out, const std::vector<uint32_t> & codes,
                uint32_t bits) {
    const size_t bytes = (codes.size() * bits + 7) / 8;
    const size_t base = out.size();
    out.resize(base + bytes, 0);
    uint32_t bitpos = 0;
    for (uint32_t c : codes) {
        for (uint32_t b = 0; b < bits; ++b) {
            if ((c >> b) & 1u) out[base + bitpos / 8] |= static_cast<uint8_t>(1u << (bitpos % 8));
            ++bitpos;
        }
    }
}

uint32_t unpack_code(const uint8_t * p, uint32_t index, uint32_t bits) {
    uint32_t v = 0;
    for (uint32_t b = 0; b < bits; ++b) {
        const uint32_t bit = index * bits + b;
        v |= static_cast<uint32_t>((p[bit / 8] >> (bit % 8)) & 1u) << b;
    }
    return v;
}

struct QuantOutcome {
    double   rel_error = 0.0;
    double   max_abs_error = 0.0;
    double   sse = 0.0;
    double   energy = 0.0;
    uint64_t scale_bytes = 0;
    uint64_t code_bytes = 0;
};

// Quantizes `residual`, appends the wire bytes to `out`, and reconstructs
// `base + dequant` into `recon_out` so the caller can measure the exact error
// the decoder will see.
QuantOutcome quantize_and_measure(const float * residual, size_t n, const float * base,
                                  const float * reference, uint32_t bits, uint32_t block,
                                  bool rotate, std::vector<uint8_t> & out,
                                  std::vector<float> & recon_out) {
    QuantOutcome q;
    recon_out.assign(n, 0.0f);
    std::vector<double>   buf(block);
    std::vector<double>   dbuf(block);
    std::vector<uint32_t> codes(block);
    const uint32_t qmax = max_code(bits);
    const double inv = rotate ? 1.0 / std::sqrt(static_cast<double>(block)) : 1.0;

    for (size_t off = 0; off < n; off += block) {
        const uint32_t count = static_cast<uint32_t>(std::min<size_t>(block, n - off));
        for (uint32_t i = 0; i < count; ++i) buf[i] = static_cast<double>(residual[off + i]);
        for (uint32_t i = count; i < block; ++i) buf[i] = 0.0;
        if (rotate) {
            wht(buf);
            for (uint32_t i = 0; i < block; ++i) buf[i] *= inv;
        }

        double maxabs = 0.0;
        for (uint32_t i = 0; i < block; ++i) maxabs = std::max(maxabs, std::fabs(buf[i]));
        const double scale = maxabs > 0.0 ? maxabs / static_cast<double>(qmax) : 0.0;
        push_f32(out, static_cast<float>(scale));
        q.scale_bytes += 4;

        for (uint32_t i = 0; i < block; ++i) {
            long code = 0;
            if (scale > 0.0) code = std::lround(buf[i] / scale);
            if (code > static_cast<long>(qmax)) code = static_cast<long>(qmax);
            if (code < -static_cast<long>(qmax)) code = -static_cast<long>(qmax);
            codes[i] = static_cast<uint32_t>(code < 0 ? code + (1 << bits) : code);
        }
        pack_codes(out, codes, bits);
        q.code_bytes += (static_cast<uint64_t>(block) * bits + 7) / 8;

        for (uint32_t i = 0; i < block; ++i) {
            int code = static_cast<int>(codes[i]);
            if (code >= (1 << (bits - 1))) code -= (1 << bits);
            dbuf[i] = static_cast<double>(code) * scale;
        }
        if (rotate) {
            wht(dbuf);
            for (uint32_t i = 0; i < block; ++i) dbuf[i] *= inv;
        }
        for (uint32_t i = 0; i < count; ++i) {
            const double v = (base != nullptr ? static_cast<double>(base[off + i]) : 0.0) + dbuf[i];
            recon_out[off + i] = static_cast<float>(v);
        }
    }

    double maxa = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double e = static_cast<double>(reference[i]) - static_cast<double>(recon_out[i]);
        q.sse += e * e;
        q.energy += static_cast<double>(reference[i]) * static_cast<double>(reference[i]);
        maxa = std::max(maxa, std::fabs(e));
    }
    q.max_abs_error = maxa;
    q.rel_error = q.energy > 0.0
            ? std::sqrt(q.sse / q.energy)
            : (q.sse > 0.0 ? kInf : 0.0);
    return q;
}

// Decodes one quantized matrix. `consumed` advances on success.
KvxStatus dequantize_matrix(const uint8_t * p, size_t avail, size_t n, uint32_t bits,
                            uint32_t block, bool rotate, std::vector<float> & out,
                            size_t & consumed) {
    out.assign(n, 0.0f);
    std::vector<double> dbuf(block);
    const size_t code_bytes = (static_cast<size_t>(block) * bits + 7) / 8;
    const size_t block_bytes = 4 + code_bytes;
    const double inv = rotate ? 1.0 / std::sqrt(static_cast<double>(block)) : 1.0;
    size_t off = 0;

    while (off < n) {
        if (avail < block_bytes) return KvxStatus::TruncatedWire;
        const float scale = read_f32(p);
        if (!std::isfinite(scale) || scale < 0.0f) return KvxStatus::MalformedPayload;
        const uint8_t * codes = p + 4;
        for (uint32_t i = 0; i < block; ++i) {
            int code = static_cast<int>(unpack_code(codes, i, bits));
            if (code >= (1 << (bits - 1))) code -= (1 << bits);
            dbuf[i] = static_cast<double>(code) * static_cast<double>(scale);
        }
        if (rotate) {
            wht(dbuf);
            for (uint32_t i = 0; i < block; ++i) dbuf[i] *= inv;
        }
        const uint32_t count = static_cast<uint32_t>(std::min<size_t>(block, n - off));
        for (uint32_t i = 0; i < count; ++i) {
            const float v = static_cast<float>(dbuf[i]);
            if (!std::isfinite(v)) return KvxStatus::NonFiniteDecoded;
            out[off + i] = v;
        }
        p += block_bytes;
        avail -= block_bytes;
        consumed += block_bytes;
        off += count;
    }
    return KvxStatus::Ok;
}

uint64_t quant_block_bytes(uint32_t block, uint32_t bits) {
    return 4 + (static_cast<uint64_t>(block) * bits + 7) / 8;
}

uint64_t quant_matrix_bytes(uint64_t n, uint32_t block, uint32_t bits) {
    return ceil_div(n, block) * quant_block_bytes(block, bits);
}

// --- symmetric eigen-solve (cyclic Jacobi) ------------------------------------

// Diagonalizes the symmetric n x n matrix `a` (destroyed). Eigenvalues are
// sorted descending with a stable index tie-break; `evecs` is column-major by
// eigenvector index: evecs[i*n + j] is component i of eigenvector j.
void jacobi_eigen(std::vector<double> & a, int n, std::vector<double> & evals,
                  std::vector<double> & evecs) {
    evecs.assign(static_cast<size_t>(n) * n, 0.0);
    for (int i = 0; i < n; ++i) evecs[static_cast<size_t>(i) * n + i] = 1.0;

    for (int sweep = 0; sweep < 64; ++sweep) {
        double off = 0.0;
        double diag = 0.0;
        for (int i = 0; i < n; ++i) {
            diag += a[static_cast<size_t>(i) * n + i] * a[static_cast<size_t>(i) * n + i];
            for (int j = i + 1; j < n; ++j) {
                off += a[static_cast<size_t>(i) * n + j] * a[static_cast<size_t>(i) * n + j];
            }
        }
        off = std::sqrt(2.0 * off);
        diag = std::sqrt(diag);
        if (off <= 1e-13 * (diag + 1e-300)) break;

        for (int p = 0; p + 1 < n; ++p) {
            for (int q = p + 1; q < n; ++q) {
                const double apq = a[static_cast<size_t>(p) * n + q];
                if (std::fabs(apq) <= 1e-300) continue;
                const double app = a[static_cast<size_t>(p) * n + p];
                const double aqq = a[static_cast<size_t>(q) * n + q];
                const double theta = (aqq - app) / (2.0 * apq);
                double t = 0.0;
                if (theta == 0.0) {
                    t = 1.0;
                } else {
                    const double sign = theta > 0.0 ? 1.0 : -1.0;
                    t = sign / (std::fabs(theta) + std::sqrt(theta * theta + 1.0));
                }
                const double c = 1.0 / std::sqrt(t * t + 1.0);
                const double s = t * c;

                for (int k = 0; k < n; ++k) {
                    if (k == p || k == q) continue;
                    const double akp = a[static_cast<size_t>(k) * n + p];
                    const double akq = a[static_cast<size_t>(k) * n + q];
                    a[static_cast<size_t>(k) * n + p] = c * akp - s * akq;
                    a[static_cast<size_t>(p) * n + k] = a[static_cast<size_t>(k) * n + p];
                    a[static_cast<size_t>(k) * n + q] = s * akp + c * akq;
                    a[static_cast<size_t>(q) * n + k] = a[static_cast<size_t>(k) * n + q];
                }
                a[static_cast<size_t>(p) * n + p] = app - t * apq;
                a[static_cast<size_t>(q) * n + q] = aqq + t * apq;
                a[static_cast<size_t>(p) * n + q] = 0.0;
                a[static_cast<size_t>(q) * n + p] = 0.0;

                for (int k = 0; k < n; ++k) {
                    const double vkp = evecs[static_cast<size_t>(k) * n + p];
                    const double vkq = evecs[static_cast<size_t>(k) * n + q];
                    evecs[static_cast<size_t>(k) * n + p] = c * vkp - s * vkq;
                    evecs[static_cast<size_t>(k) * n + q] = s * vkp + c * vkq;
                }
            }
        }
    }

    evals.resize(n);
    for (int i = 0; i < n; ++i) evals[i] = a[static_cast<size_t>(i) * n + i];

    std::vector<int> order(n);
    for (int i = 0; i < n; ++i) order[i] = i;
    std::stable_sort(order.begin(), order.end(),
                     [&](int x, int y) { return evals[x] > evals[y]; });

    std::vector<double> tmp(evecs.size());
    for (int j = 0; j < n; ++j) {
        for (int i = 0; i < n; ++i) {
            tmp[static_cast<size_t>(i) * n + j] = evecs[static_cast<size_t>(i) * n + order[j]];
        }
    }
    evecs.swap(tmp);
    std::vector<double> sorted(n);
    for (int j = 0; j < n; ++j) sorted[j] = evals[order[j]];
    evals.swap(sorted);
}

// --- Cholesky solve ----------------------------------------------------------

// Solves G X = B for symmetric positive-definite G (r x r) in place: G becomes
// its lower Cholesky factor and B (r x nrhs) becomes the solution.
bool cholesky_solve(std::vector<double> & G, int r, std::vector<double> & B, int nrhs) {
    for (int i = 0; i < r; ++i) {
        for (int j = 0; j <= i; ++j) {
            double sum = G[static_cast<size_t>(i) * r + j];
            for (int k = 0; k < j; ++k) {
                sum -= G[static_cast<size_t>(i) * r + k] * G[static_cast<size_t>(j) * r + k];
            }
            if (i == j) {
                if (!(sum > 0.0)) return false;
                G[static_cast<size_t>(i) * r + i] = std::sqrt(sum);
            } else {
                G[static_cast<size_t>(i) * r + j] = sum / G[static_cast<size_t>(j) * r + j];
            }
        }
    }
    for (int i = 0; i < r; ++i) {
        for (int c = 0; c < nrhs; ++c) {
            double sum = B[static_cast<size_t>(i) * nrhs + c];
            for (int k = 0; k < i; ++k) {
                sum -= G[static_cast<size_t>(i) * r + k] * B[static_cast<size_t>(k) * nrhs + c];
            }
            B[static_cast<size_t>(i) * nrhs + c] = sum / G[static_cast<size_t>(i) * r + i];
        }
    }
    for (int i = r - 1; i >= 0; --i) {
        for (int c = 0; c < nrhs; ++c) {
            double sum = B[static_cast<size_t>(i) * nrhs + c];
            for (int k = i + 1; k < r; ++k) {
                sum -= G[static_cast<size_t>(k) * r + i] * B[static_cast<size_t>(k) * nrhs + c];
            }
            B[static_cast<size_t>(i) * nrhs + c] = sum / G[static_cast<size_t>(i) * r + i];
        }
    }
    return true;
}

// --- predictor ---------------------------------------------------------------

struct PredictorCore {
    uint32_t           rank = 0;
    std::vector<float> q; // dim x rank, Q[i * rank + j]
    std::vector<float> c; // rank x dim, C[j * dim + d]
};

struct Basis {
    uint32_t            dim = 0;
    uint32_t            effective_rank = 0;
    std::vector<double> evecs; // dim x dim
    std::vector<double> mean_x;
    std::vector<double> mean_y;
};

void row_means(const float * mat, const std::vector<uint32_t> & rows, uint32_t dim,
               std::vector<double> & mean) {
    mean.assign(dim, 0.0);
    if (rows.empty()) return;
    for (uint32_t r : rows) {
        for (uint32_t d = 0; d < dim; ++d) mean[d] += static_cast<double>(mat[static_cast<size_t>(r) * dim + d]);
    }
    const double inv = 1.0 / static_cast<double>(rows.size());
    for (uint32_t d = 0; d < dim; ++d) mean[d] *= inv;
}

void gather_rows(const float * mat, const std::vector<uint32_t> & rows, uint32_t dim,
                 std::vector<float> & out) {
    out.resize(rows.size() * dim);
    for (size_t i = 0; i < rows.size(); ++i) {
        std::memcpy(out.data() + i * dim, mat + static_cast<size_t>(rows[i]) * dim,
                    sizeof(float) * dim);
    }
}

double rel_frobenius(const float * ref, const float * got, size_t n, double & max_abs) {
    double sse = 0.0;
    double energy = 0.0;
    max_abs = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double e = static_cast<double>(ref[i]) - static_cast<double>(got[i]);
        sse += e * e;
        energy += static_cast<double>(ref[i]) * static_cast<double>(ref[i]);
        max_abs = std::max(max_abs, std::fabs(e));
    }
    if (energy > 0.0) return std::sqrt(sse / energy);
    return sse > 0.0 ? kInf : 0.0;
}

bool prepare_basis(const float * X, const float * Y, const std::vector<uint32_t> & rows,
                   uint32_t dim, Basis & basis) {
    if (rows.empty() || dim == 0) return false;
    basis.dim = dim;
    row_means(X, rows, dim, basis.mean_x);
    row_means(Y, rows, dim, basis.mean_y);

    const int n = static_cast<int>(dim);
    std::vector<double> cov(static_cast<size_t>(n) * n, 0.0);
    for (uint32_t r : rows) {
        const float * x = X + static_cast<size_t>(r) * dim;
        for (int i = 0; i < n; ++i) {
            const double xi = static_cast<double>(x[i]) - basis.mean_x[i];
            for (int j = 0; j <= i; ++j) {
                const double xj = static_cast<double>(x[j]) - basis.mean_x[j];
                cov[static_cast<size_t>(i) * n + j] += xi * xj;
            }
        }
    }
    const double inv = 1.0 / static_cast<double>(rows.size());
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j <= i; ++j) {
            const double v = cov[static_cast<size_t>(i) * n + j] * inv;
            cov[static_cast<size_t>(i) * n + j] = v;
            cov[static_cast<size_t>(j) * n + i] = v;
        }
    }

    std::vector<double> evals;
    jacobi_eigen(cov, n, evals, basis.evecs);
    const double top = evals.empty() ? 0.0 : evals[0];
    const double floor = std::max(top, 0.0) * 1e-12;
    basis.effective_rank = 0;
    for (int i = 0; i < n; ++i) {
        if (evals[i] > floor) ++basis.effective_rank;
    }
    return true;
}

// Fits the ridge coefficients for the top-`rank` columns of the prepared basis.
bool fit_from_basis(const float * X, const float * Y, const std::vector<uint32_t> & rows,
                    uint32_t dim, uint32_t rank, double lambda, const Basis & basis,
                    PredictorCore & core) {
    if (rank == 0 || rank > basis.effective_rank || rank > dim || rows.empty()) return false;
    core.rank = rank;
    core.q.assign(static_cast<size_t>(dim) * rank, 0.0f);
    for (uint32_t i = 0; i < dim; ++i) {
        for (uint32_t j = 0; j < rank; ++j) {
            core.q[static_cast<size_t>(i) * rank + j] =
                    static_cast<float>(basis.evecs[static_cast<size_t>(i) * dim + j]);
        }
    }

    const size_t n = rows.size();
    std::vector<double> z(n * rank, 0.0);
    for (size_t t = 0; t < n; ++t) {
        const float * x = X + static_cast<size_t>(rows[t]) * dim;
        for (uint32_t i = 0; i < dim; ++i) {
            const double xi = static_cast<double>(x[i]) - basis.mean_x[i];
            if (xi == 0.0) continue;
            for (uint32_t j = 0; j < rank; ++j) {
                z[t * rank + j] += xi * static_cast<double>(core.q[static_cast<size_t>(i) * rank + j]);
            }
        }
    }

    std::vector<double> G(static_cast<size_t>(rank) * rank, 0.0);
    for (uint32_t i = 0; i < rank; ++i) {
        for (uint32_t j = 0; j <= i; ++j) {
            double s = 0.0;
            for (size_t t = 0; t < n; ++t) s += z[t * rank + i] * z[t * rank + j];
            G[static_cast<size_t>(i) * rank + j] = s;
            G[static_cast<size_t>(j) * rank + i] = s;
        }
    }
    const double lam = std::max(lambda, kRidgeFloor);
    for (uint32_t i = 0; i < rank; ++i) G[static_cast<size_t>(i) * rank + i] += lam;

    std::vector<double> B(static_cast<size_t>(rank) * dim, 0.0);
    for (size_t t = 0; t < n; ++t) {
        const float * y = Y + static_cast<size_t>(rows[t]) * dim;
        for (uint32_t j = 0; j < rank; ++j) {
            const double zj = z[t * rank + j];
            if (zj == 0.0) continue;
            for (uint32_t d = 0; d < dim; ++d) {
                B[static_cast<size_t>(j) * dim + d] +=
                        zj * (static_cast<double>(y[d]) - basis.mean_y[d]);
            }
        }
    }
    if (!cholesky_solve(G, static_cast<int>(rank), B, static_cast<int>(dim))) return false;

    core.c.assign(static_cast<size_t>(rank) * dim, 0.0f);
    for (size_t i = 0; i < core.c.size(); ++i) core.c[i] = static_cast<float>(B[i]);
    return true;
}

void make_bias(const PredictorCore & core, const std::vector<double> & mean_x,
               const std::vector<double> & mean_y, std::vector<float> & bias) {
    const uint32_t dim = static_cast<uint32_t>(mean_y.size());
    bias.assign(dim, 0.0f);
    std::vector<double> mxq(core.rank, 0.0);
    for (uint32_t i = 0; i < dim; ++i) {
        for (uint32_t j = 0; j < core.rank; ++j) {
            mxq[j] += mean_x[i] * static_cast<double>(core.q[static_cast<size_t>(i) * core.rank + j]);
        }
    }
    for (uint32_t d = 0; d < dim; ++d) {
        double v = mean_y[d];
        for (uint32_t j = 0; j < core.rank; ++j) {
            v -= mxq[j] * static_cast<double>(core.c[static_cast<size_t>(j) * dim + d]);
        }
        bias[d] = static_cast<float>(v);
    }
}

void apply_core(const PredictorCore & core, const std::vector<float> & bias,
                const float * X, uint32_t rows, uint32_t dim, std::vector<float> & yhat) {
    yhat.assign(static_cast<size_t>(rows) * dim, 0.0f);
    std::vector<double> z(core.rank, 0.0);
    for (uint32_t t = 0; t < rows; ++t) {
        const float * x = X + static_cast<size_t>(t) * dim;
        for (uint32_t j = 0; j < core.rank; ++j) {
            double s = 0.0;
            for (uint32_t i = 0; i < dim; ++i) {
                s += static_cast<double>(x[i]) * static_cast<double>(core.q[static_cast<size_t>(i) * core.rank + j]);
            }
            z[j] = s;
        }
        for (uint32_t d = 0; d < dim; ++d) {
            double s = static_cast<double>(bias[d]);
            for (uint32_t j = 0; j < core.rank; ++j) {
                s += z[j] * static_cast<double>(core.c[static_cast<size_t>(j) * dim + d]);
            }
            yhat[static_cast<size_t>(t) * dim + d] = static_cast<float>(s);
        }
    }
}

std::vector<uint32_t> fit_rows(uint32_t tokens) {
    std::vector<uint32_t> rows;
    if (tokens < 2) {
        for (uint32_t t = 0; t < tokens; ++t) rows.push_back(t);
    } else {
        for (uint32_t t = 0; t < tokens; t += 2) rows.push_back(t);
    }
    return rows;
}

std::vector<uint32_t> val_rows(uint32_t tokens) {
    std::vector<uint32_t> rows;
    if (tokens < 2) {
        for (uint32_t t = 0; t < tokens; ++t) rows.push_back(t);
    } else {
        for (uint32_t t = 1; t < tokens; t += 2) rows.push_back(t);
    }
    return rows;
}

// Per-head rank selection on the holdout split. Rank 0 means "no predictor".
uint32_t select_head_rank(const float * prev, const float * cur, uint32_t tokens, uint32_t dim,
                          const KvCrossLayerConfig & cfg, double & out_err) {
    const std::vector<uint32_t> fit = fit_rows(tokens);
    const std::vector<uint32_t> val = val_rows(tokens);

    std::vector<double> mean_y;
    row_means(cur, fit, dim, mean_y);
    std::vector<float> xv;
    std::vector<float> yv;
    gather_rows(prev, val, dim, xv);
    gather_rows(cur, val, dim, yv);
    const size_t vn = val.size() * dim;

    double maxa = 0.0;
    double err0 = 0.0;
    {
        std::vector<float> yhat(vn, 0.0f);
        for (size_t t = 0; t < val.size(); ++t) {
            for (uint32_t d = 0; d < dim; ++d) yhat[t * dim + d] = static_cast<float>(mean_y[d]);
        }
        err0 = rel_frobenius(yv.data(), yhat.data(), vn, maxa);
    }

    Basis basis;
    if (!prepare_basis(prev, cur, fit, dim, basis)) {
        out_err = err0;
        return 0;
    }
    uint32_t max_rank = cfg.max_rank;
    max_rank = std::min(max_rank, dim);
    max_rank = std::min<uint32_t>(max_rank, static_cast<uint32_t>(fit.size()));
    max_rank = std::min(max_rank, basis.effective_rank);

    double best_err = err0;
    uint32_t best_rank = 0;
    std::vector<float> yhat;
    for (uint32_t r = 1; r <= max_rank; ++r) {
        PredictorCore core;
        if (!fit_from_basis(prev, cur, fit, dim, r, cfg.ridge_lambda, basis, core)) continue;
        std::vector<float> bias;
        make_bias(core, basis.mean_x, basis.mean_y, bias);
        apply_core(core, bias, xv.data(), static_cast<uint32_t>(val.size()), dim, yhat);
        double ma = 0.0;
        const double e = rel_frobenius(yv.data(), yhat.data(), vn, ma);
        if (e < best_err) {
            best_err = e;
            best_rank = r;
        }
    }
    if (best_rank > 0 && best_err >= err0 * (1.0 - cfg.min_improvement)) {
        best_rank = 0;
        best_err = err0;
    }
    out_err = best_err;
    return best_rank;
}

// Shared-across-heads rank selection. The basis and coefficients are fit on
// stacked per-head-centered rows; each head keeps its own bias.
uint32_t select_shared_rank(const float * prev, const float * cur, uint32_t heads,
                            uint32_t tokens, uint32_t dim, const KvCrossLayerConfig & cfg,
                            double & out_err) {
    const std::vector<uint32_t> fit = fit_rows(tokens);
    const std::vector<uint32_t> val = val_rows(tokens);
    const size_t per_head = static_cast<size_t>(tokens) * dim;

    std::vector<std::vector<double>> mxf(heads), myf(heads);
    for (uint32_t h = 0; h < heads; ++h) {
        row_means(prev + h * per_head, fit, dim, mxf[h]);
        row_means(cur + h * per_head, fit, dim, myf[h]);
    }

    std::vector<float> Xs;
    std::vector<float> Ys;
    Xs.reserve(fit.size() * heads * dim);
    Ys.reserve(fit.size() * heads * dim);
    for (uint32_t h = 0; h < heads; ++h) {
        for (uint32_t t : fit) {
            for (uint32_t d = 0; d < dim; ++d) {
                Xs.push_back(static_cast<float>(static_cast<double>(prev[h * per_head + static_cast<size_t>(t) * dim + d]) - mxf[h][d]));
                Ys.push_back(static_cast<float>(static_cast<double>(cur[h * per_head + static_cast<size_t>(t) * dim + d]) - myf[h][d]));
            }
        }
    }
    std::vector<uint32_t> srows(Xs.size() / dim);
    for (uint32_t i = 0; i < srows.size(); ++i) srows[i] = i;

    // r = 0: predict each head's holdout mean.
    double energy = 0.0;
    double sse0 = 0.0;
    for (uint32_t h = 0; h < heads; ++h) {
        for (uint32_t t : val) {
            for (uint32_t d = 0; d < dim; ++d) {
                const double y = cur[h * per_head + static_cast<size_t>(t) * dim + d];
                const double e = y - myf[h][d];
                energy += y * y;
                sse0 += e * e;
            }
        }
    }
    double err0 = energy > 0.0 ? std::sqrt(sse0 / energy) : (sse0 > 0.0 ? kInf : 0.0);

    Basis basis;
    if (!prepare_basis(Xs.data(), Ys.data(), srows, dim, basis)) {
        out_err = err0;
        return 0;
    }
    uint32_t max_rank = cfg.max_rank;
    max_rank = std::min(max_rank, dim);
    max_rank = std::min<uint32_t>(max_rank, static_cast<uint32_t>(srows.size()));
    max_rank = std::min(max_rank, basis.effective_rank);

    double best_err = err0;
    uint32_t best_rank = 0;
    std::vector<float> yhat;
    std::vector<float> xv;
    std::vector<float> yv;
    for (uint32_t r = 1; r <= max_rank; ++r) {
        PredictorCore core;
        if (!fit_from_basis(Xs.data(), Ys.data(), srows, dim, r, cfg.ridge_lambda, basis, core)) continue;
        double sse = 0.0;
        double en = 0.0;
        for (uint32_t h = 0; h < heads; ++h) {
            std::vector<float> bias;
            make_bias(core, mxf[h], myf[h], bias);
            gather_rows(prev + h * per_head, val, dim, xv);
            gather_rows(cur + h * per_head, val, dim, yv);
            apply_core(core, bias, xv.data(), static_cast<uint32_t>(val.size()), dim, yhat);
            for (size_t i = 0; i < yv.size(); ++i) {
                const double e = static_cast<double>(yv[i]) - static_cast<double>(yhat[i]);
                sse += e * e;
                en += static_cast<double>(yv[i]) * static_cast<double>(yv[i]);
            }
        }
        const double e = en > 0.0 ? std::sqrt(sse / en) : (sse > 0.0 ? kInf : 0.0);
        if (e < best_err) {
            best_err = e;
            best_rank = r;
        }
    }
    if (best_rank > 0 && best_err >= err0 * (1.0 - cfg.min_improvement)) {
        best_rank = 0;
        best_err = err0;
    }
    out_err = best_err;
    return best_rank;
}

bool fit_head_full(const float * prev, const float * cur, uint32_t tokens, uint32_t dim,
                   uint32_t rank, double lambda, PredictorCore & core,
                   std::vector<float> & bias) {
    std::vector<uint32_t> rows(tokens);
    for (uint32_t t = 0; t < tokens; ++t) rows[t] = t;
    Basis basis;
    if (!prepare_basis(prev, cur, rows, dim, basis)) return false;
    if (rank > basis.effective_rank) return false;
    if (!fit_from_basis(prev, cur, rows, dim, rank, lambda, basis, core)) return false;
    make_bias(core, basis.mean_x, basis.mean_y, bias);
    return true;
}

bool fit_shared_full(const float * prev, const float * cur, uint32_t heads, uint32_t tokens,
                     uint32_t dim, uint32_t rank, double lambda, PredictorCore & core,
                     std::vector<std::vector<float>> & biases) {
    const size_t per_head = static_cast<size_t>(tokens) * dim;
    std::vector<std::vector<double>> mx(heads), my(heads);
    for (uint32_t h = 0; h < heads; ++h) {
        std::vector<uint32_t> rows(tokens);
        for (uint32_t t = 0; t < tokens; ++t) rows[t] = t;
        row_means(prev + h * per_head, rows, dim, mx[h]);
        row_means(cur + h * per_head, rows, dim, my[h]);
    }
    std::vector<float> Xs;
    std::vector<float> Ys;
    Xs.reserve(per_head * heads);
    Ys.reserve(per_head * heads);
    for (uint32_t h = 0; h < heads; ++h) {
        for (uint32_t t = 0; t < tokens; ++t) {
            for (uint32_t d = 0; d < dim; ++d) {
                Xs.push_back(static_cast<float>(static_cast<double>(prev[h * per_head + static_cast<size_t>(t) * dim + d]) - mx[h][d]));
                Ys.push_back(static_cast<float>(static_cast<double>(cur[h * per_head + static_cast<size_t>(t) * dim + d]) - my[h][d]));
            }
        }
    }
    std::vector<uint32_t> rows(Xs.size() / dim);
    for (uint32_t i = 0; i < rows.size(); ++i) rows[i] = i;
    Basis basis;
    if (!prepare_basis(Xs.data(), Ys.data(), rows, dim, basis)) return false;
    if (rank > basis.effective_rank) return false;
    if (!fit_from_basis(Xs.data(), Ys.data(), rows, dim, rank, lambda, basis, core)) return false;
    biases.assign(heads, std::vector<float>());
    for (uint32_t h = 0; h < heads; ++h) make_bias(core, mx[h], my[h], biases[h]);
    return true;
}

// --- layer planning ----------------------------------------------------------

struct HeadPlan {
    uint8_t            mode = kHeadQuant;
    uint32_t           rank = 0;
    PredictorCore      core;
    std::vector<float> bias;
};

struct LayerPlan {
    uint8_t                 scope = kScopeNone;
    uint32_t                shared_rank = 0;
    PredictorCore           shared_core;
    std::vector<HeadPlan>   heads;
};

uint64_t predictor_ops(uint32_t heads, uint32_t tokens, uint32_t dim) {
    const uint64_t rows = static_cast<uint64_t>(heads) * tokens;
    return rows * dim * dim + static_cast<uint64_t>(dim) * dim * dim;
}

void plan_layer(const float * prev, const float * cur, uint32_t heads, uint32_t tokens,
                uint32_t dim, const KvCrossLayerConfig & cfg, LayerPlan & plan) {
    plan = LayerPlan();
    plan.heads.assign(heads, HeadPlan());

    if (dim > kKvxMaxPredictorDim) return;
    if (predictor_ops(heads, tokens, dim) > kMaxPredictorOps) return;

    double shared_err = kInf;
    uint32_t shared_rank = 0;
    if (cfg.allow_shared_predictor) {
        shared_rank = select_shared_rank(prev, cur, heads, tokens, dim, cfg, shared_err);
    }

    std::vector<uint32_t> ranks(heads, 0);
    std::vector<double> errs(heads, kInf);
    double perhead_err = 0.0;
    bool perhead_any = false;
    if (cfg.allow_per_head_predictor) {
        double sum = 0.0;
        for (uint32_t h = 0; h < heads; ++h) {
            const size_t off = static_cast<size_t>(h) * tokens * dim;
            ranks[h] = select_head_rank(prev + off, cur + off, tokens, dim, cfg, errs[h]);
            sum += errs[h];
            perhead_any = perhead_any || ranks[h] > 0;
        }
        perhead_err = heads > 0 ? sum / static_cast<double>(heads) : kInf;
    }

    bool use_shared = false;
    if (shared_rank > 0 && perhead_any) {
        use_shared = !(perhead_err < shared_err * (1.0 - cfg.min_improvement));
    } else if (shared_rank > 0) {
        use_shared = true;
    } else if (!perhead_any) {
        return;
    }

    if (use_shared) {
        std::vector<std::vector<float>> biases;
        if (!fit_shared_full(prev, cur, heads, tokens, dim, shared_rank, cfg.ridge_lambda,
                             plan.shared_core, biases)) {
            return;
        }
        plan.scope = kScopeShared;
        plan.shared_rank = shared_rank;
        for (uint32_t h = 0; h < heads; ++h) {
            plan.heads[h].mode = kHeadPredictor;
            plan.heads[h].rank = shared_rank;
            plan.heads[h].bias = biases[h];
        }
        return;
    }

    plan.scope = kScopeHead;
    bool any = false;
    for (uint32_t h = 0; h < heads; ++h) {
        if (ranks[h] == 0) continue;
        const size_t off = static_cast<size_t>(h) * tokens * dim;
        PredictorCore core;
        std::vector<float> bias;
        if (!fit_head_full(prev + off, cur + off, tokens, dim, ranks[h], cfg.ridge_lambda,
                           core, bias)) {
            continue;
        }
        plan.heads[h].mode = kHeadPredictor;
        plan.heads[h].rank = ranks[h];
        plan.heads[h].core = core;
        plan.heads[h].bias = bias;
        any = true;
    }
    if (!any) plan.scope = kScopeNone;
}

// --- wire header -------------------------------------------------------------

struct WireHeader {
    uint32_t layers = 0;
    uint32_t heads = 0;
    uint32_t tokens = 0;
    uint32_t dim = 0;
    uint32_t bits = 0;
    uint32_t block = 0;
    uint8_t  flags = 0;
    uint64_t payload_bytes = 0;
    float    max_rel_error = 0.0f;
};

KvxStatus parse_header(const uint8_t * wire, size_t len, WireHeader & h) {
    if (wire == nullptr) return KvxStatus::InvalidArgument;
    if (len < kKvxHeaderBytes) return KvxStatus::TruncatedWire;
    if (std::memcmp(wire, kKvxMagic, 4) != 0) return KvxStatus::BadMagic;
    if (read_u16(wire + 4) != kKvxVersion) return KvxStatus::UnsupportedVersion;
    if (wire[6] != kKvxCodecClassical) return KvxStatus::MalformedPayload;
    h.flags = wire[7];
    if ((h.flags & ~kKnownFlags) != 0) return KvxStatus::MalformedPayload;
    h.layers = read_u32(wire + 8);
    h.heads = read_u32(wire + 12);
    h.tokens = read_u32(wire + 16);
    h.dim = read_u32(wire + 20);
    h.bits = wire[24];
    if (wire[25] != 0 || wire[26] != 0 || wire[27] != 0) return KvxStatus::MalformedPayload;
    h.block = read_u32(wire + 28);
    {
        const uint32_t bits = read_u32(wire + 32);
        std::memcpy(&h.max_rel_error, &bits, sizeof(h.max_rel_error));
    }
    h.payload_bytes = read_u32(wire + 36);

    if (h.layers == 0 || h.layers > kKvxMaxLayers) return KvxStatus::MalformedPayload;
    if (h.heads == 0 || h.heads > kKvxMaxHeads) return KvxStatus::MalformedPayload;
    if (h.tokens == 0 || h.tokens > kKvxMaxTokens) return KvxStatus::MalformedPayload;
    if (h.dim == 0 || h.dim > kKvxMaxDim) return KvxStatus::MalformedPayload;
    if (h.bits < kKvxMinBits || h.bits > kKvxMaxBits) return KvxStatus::MalformedPayload;
    if (h.block < 1 || h.block > kKvxMaxBlockSize) return KvxStatus::MalformedPayload;
    if ((h.flags & kFlagRotated) != 0 && !is_pow2(h.block)) return KvxStatus::MalformedPayload;
    if (!std::isfinite(h.max_rel_error) || h.max_rel_error < 0.0f || h.max_rel_error > 1.0f) {
        return KvxStatus::MalformedPayload;
    }

    uint64_t elements = 0;
    if (!compute_elements(h.layers, h.heads, h.tokens, h.dim, elements)) {
        return KvxStatus::SizeOverflow;
    }
    if (elements > kKvxMaxElements) return KvxStatus::SizeOverflow;
    if (h.payload_bytes > kKvxMaxPayloadBytes) return KvxStatus::SizeOverflow;
    for (size_t i = 80; i < kKvxHeaderBytes; ++i) {
        if (wire[i] != 0) return KvxStatus::MalformedPayload;
    }

    const size_t body = len - kKvxHeaderBytes;
    if (h.payload_bytes > body) return KvxStatus::TruncatedWire;
    if (h.payload_bytes < body) return KvxStatus::MalformedPayload;

    uint64_t checksum = fnv1a64(kFnvOffsetBasis, wire, 40);
    checksum = fnv1a64(checksum, wire + kKvxHeaderBytes, static_cast<size_t>(h.payload_bytes));
    if (checksum != read_u64(wire + 40)) return KvxStatus::ChecksumMismatch;

    Sha256 sha;
    sha.init();
    sha.update(wire, 48);
    sha.update(wire + kKvxHeaderBytes, static_cast<size_t>(h.payload_bytes));
    const std::array<uint8_t, 32> digest = sha.final();
    if (std::memcmp(digest.data(), wire + 48, 32) != 0) return KvxStatus::DigestMismatch;

    return KvxStatus::Ok;
}

bool take(size_t & pos, size_t len, size_t n) {
    if (pos > len || n > len - pos) return false;
    pos += n;
    return true;
}

KvxStatus read_core(const uint8_t * payload, size_t len, size_t & pos, uint32_t dim,
                    PredictorCore & core) {
    if (!take(pos, len, 4)) return KvxStatus::TruncatedWire;
    core.rank = read_u32(payload + pos - 4);
    if (core.rank == 0 || core.rank > kKvxMaxRank || core.rank > dim) {
        return KvxStatus::MalformedPayload;
    }
    const size_t floats = static_cast<size_t>(dim) * core.rank;
    const size_t bytes = floats * 2 * sizeof(float);
    if (!take(pos, len, bytes)) return KvxStatus::TruncatedWire;
    core.q.resize(floats);
    core.c.resize(floats);
    for (size_t i = 0; i < floats; ++i) {
        core.q[i] = read_f32(payload + pos - bytes + i * 4);
        core.c[i] = read_f32(payload + pos - bytes + (floats + i) * 4);
        if (!std::isfinite(core.q[i]) || !std::isfinite(core.c[i])) {
            return KvxStatus::MalformedPayload;
        }
    }
    return KvxStatus::Ok;
}

KvxStatus read_bias(const uint8_t * payload, size_t len, size_t & pos, uint32_t dim,
                    std::vector<float> & bias) {
    const size_t bytes = static_cast<size_t>(dim) * sizeof(float);
    if (!take(pos, len, bytes)) return KvxStatus::TruncatedWire;
    bias.resize(dim);
    for (uint32_t d = 0; d < dim; ++d) {
        bias[d] = read_f32(payload + pos - bytes + static_cast<size_t>(d) * 4);
        if (!std::isfinite(bias[d])) return KvxStatus::MalformedPayload;
    }
    return KvxStatus::Ok;
}

void push_core(std::vector<uint8_t> & out, const PredictorCore & core) {
    push_u32(out, core.rank);
    for (float v : core.q) push_f32(out, v);
    for (float v : core.c) push_f32(out, v);
}

} // namespace

// -----------------------------------------------------------------------------
// Configuration
// -----------------------------------------------------------------------------

bool kv_cross_layer_config_valid(const KvCrossLayerConfig & cfg) {
    if (cfg.max_rank < 1 || cfg.max_rank > kKvxMaxRank) return false;
    if (cfg.bits < kKvxMinBits || cfg.bits > kKvxMaxBits) return false;
    if (cfg.block_size < 1 || cfg.block_size > kKvxMaxBlockSize) return false;
    if (cfg.rotate_residual && !is_pow2(cfg.block_size)) return false;
    if (!std::isfinite(cfg.ridge_lambda) || cfg.ridge_lambda < 0.0) return false;
    if (!std::isfinite(cfg.max_rel_error) || cfg.max_rel_error < 0.0 || cfg.max_rel_error > 1.0) {
        return false;
    }
    if (!std::isfinite(cfg.min_improvement) || cfg.min_improvement < 0.0 || cfg.min_improvement > 1.0) {
        return false;
    }
    return true;
}

// -----------------------------------------------------------------------------
// Compress
// -----------------------------------------------------------------------------

namespace {

struct EncodeArgs {
    const float *            blocks = nullptr;
    uint32_t                 layers = 0;
    uint32_t                 heads = 0;
    uint32_t                 tokens = 0;
    uint32_t                 dim = 0;
    uint32_t                 bits = 0;
    uint32_t                 block = 0;
    bool                     rotate = false;
};

KvxStatus validate_encode_args(const EncodeArgs & a) {
    if (a.blocks == nullptr) return KvxStatus::InvalidArgument;
    if (a.layers == 0 || a.heads == 0 || a.tokens == 0 || a.dim == 0) {
        return KvxStatus::ShapeMismatch;
    }
    if (a.layers > kKvxMaxLayers || a.heads > kKvxMaxHeads ||
        a.tokens > kKvxMaxTokens || a.dim > kKvxMaxDim) {
        return KvxStatus::SizeOverflow;
    }
    if (a.bits < kKvxMinBits || a.bits > kKvxMaxBits) return KvxStatus::ConfigInvalid;
    if (a.block < 1 || a.block > kKvxMaxBlockSize) return KvxStatus::ConfigInvalid;
    if (a.rotate && !is_pow2(a.block)) return KvxStatus::ConfigInvalid;
    uint64_t elements = 0;
    if (!compute_elements(a.layers, a.heads, a.tokens, a.dim, elements)) {
        return KvxStatus::SizeOverflow;
    }
    if (elements > kKvxMaxElements) return KvxStatus::SizeOverflow;
    for (uint64_t i = 0; i < elements; ++i) {
        if (!std::isfinite(a.blocks[i])) return KvxStatus::NonFiniteInput;
    }
    return KvxStatus::Ok;
}

void append_raw_head(std::vector<uint8_t> & payload, const float * data, size_t n) {
    for (size_t i = 0; i < n; ++i) push_f32(payload, data[i]);
}

} // namespace

int32_t kv_cross_layer_compress(
        const float               * blocks,
        uint32_t                    num_layers,
        uint32_t                    num_heads,
        uint32_t                    tokens,
        uint32_t                    dim,
        const KvCrossLayerConfig  & cfg,
        std::vector<uint8_t>      & out_wire,
        KvCrossLayerStats         * stats) {
    out_wire.clear();
    if (!kv_cross_layer_config_valid(cfg)) return static_cast<int32_t>(KvxStatus::ConfigInvalid);

    EncodeArgs args;
    args.blocks = blocks;
    args.layers = num_layers;
    args.heads = num_heads;
    args.tokens = tokens;
    args.dim = dim;
    args.bits = cfg.bits;
    args.block = cfg.block_size;
    args.rotate = cfg.rotate_residual;
    const KvxStatus checked = validate_encode_args(args);
    if (checked != KvxStatus::Ok) return static_cast<int32_t>(checked);

    const size_t per_head = static_cast<size_t>(tokens) * dim;
    const size_t layer_elems = per_head * num_heads;

    KvCrossLayerStats st;
    st.num_layers = num_layers;
    st.num_heads = num_heads;
    st.tokens = tokens;
    st.dim = dim;
    st.bits = cfg.bits;
    st.block_size = cfg.block_size;
    st.rotated = cfg.rotate_residual;
    st.has_error_metrics = true;
    st.raw_bytes = static_cast<uint64_t>(num_layers) * layer_elems * sizeof(float);
    st.heads.reserve(static_cast<size_t>(num_layers) * num_heads);
    st.layers.resize(num_layers);

    std::vector<uint8_t> payload;
    payload.reserve(static_cast<size_t>(std::min<uint64_t>(st.raw_bytes, kKvxMaxPayloadBytes)));

    std::vector<float> prev_decoded;
    std::vector<float> cur_decoded(layer_elems, 0.0f);
    std::vector<float> yhat;
    std::vector<float> recon;
    std::vector<uint8_t> qbytes;

    double total_sse = 0.0;
    double total_energy = 0.0;
    double max_head_rel = 0.0;
    double max_abs = 0.0;
    bool any_predictor = false;
    bool any_raw = false;

    for (uint32_t l = 0; l < num_layers; ++l) {
        const float * cur_layer = blocks + static_cast<size_t>(l) * layer_elems;
        KvxLayerStats & ls = st.layers[l];
        ls.layer = l;

        LayerPlan plan;
        plan.heads.assign(num_heads, HeadPlan());
        if (l > 0 && !prev_decoded.empty()) {
            plan_layer(prev_decoded.data(), cur_layer, num_heads, tokens, dim, cfg, plan);
        }

        ls.scope = static_cast<KvxPredictorScope>(plan.scope);
        ls.shared_rank = plan.shared_rank;

        payload.push_back(plan.scope);
        payload.push_back(0);
        push_u16(payload, 0);
        if (plan.scope == kScopeShared) {
            push_core(payload, plan.shared_core);
            const uint64_t param_bytes =
                    static_cast<uint64_t>(4) + 2ULL * dim * plan.shared_rank * sizeof(float);
            ls.predictor_param_bytes += param_bytes;
            st.predictor_param_bytes += param_bytes;
            any_predictor = true;
        }

        double layer_rel_sum = 0.0;
        uint32_t layer_heads = 0;

        for (uint32_t h = 0; h < num_heads; ++h) {
            const size_t off = static_cast<size_t>(h) * per_head;
            const float * cur = cur_layer + off;
            const float * prev = (l > 0 && !prev_decoded.empty()) ? prev_decoded.data() + off : nullptr;

            KvxHeadStats hs;
            hs.layer = l;
            hs.head = h;
            hs.bits = cfg.bits;

            HeadPlan & hp = plan.heads[h];
            uint8_t mode = hp.mode;
            bool ood = false;
            double rel = kInf;
            double sse = 0.0;
            double energy = 0.0;
            double head_max_abs = 0.0;
            uint64_t scale_bytes = 0;
            uint64_t code_bytes = 0;
            uint64_t param_bytes = 0;
            uint64_t raw_bytes = 0;
            uint32_t rank_used = 0;

            if (mode == kHeadPredictor && prev != nullptr) {
                const PredictorCore & core = plan.scope == kScopeShared ? plan.shared_core : hp.core;
                rank_used = core.rank;
                apply_core(core, hp.bias, prev, tokens, dim, yhat);
                std::vector<float> residual(per_head);
                for (size_t i = 0; i < per_head; ++i) residual[i] = cur[i] - yhat[i];

                qbytes.clear();
                const QuantOutcome q = quantize_and_measure(
                        residual.data(), per_head, yhat.data(), cur, cfg.bits, cfg.block_size,
                        cfg.rotate_residual, qbytes, recon);
                if (q.rel_error <= cfg.max_rel_error) {
                    rel = q.rel_error;
                    sse = q.sse;
                    energy = q.energy;
                    head_max_abs = q.max_abs_error;
                    scale_bytes = q.scale_bytes;
                    code_bytes = q.code_bytes;
                    param_bytes = plan.scope == kScopeShared
                            ? static_cast<uint64_t>(dim) * sizeof(float)
                            : (4ULL + 2ULL * dim * core.rank * sizeof(float) + dim * sizeof(float));
                } else {
                    mode = kHeadQuant;
                    ood = true;
                }
            }

            if (mode == kHeadQuant) {
                qbytes.clear();
                const QuantOutcome q = quantize_and_measure(
                        cur, per_head, nullptr, cur, cfg.bits, cfg.block_size,
                        cfg.rotate_residual, qbytes, recon);
                rel = q.rel_error;
                sse = q.sse;
                energy = q.energy;
                head_max_abs = q.max_abs_error;
                scale_bytes = q.scale_bytes;
                code_bytes = q.code_bytes;
                rank_used = 0;
                if (rel > cfg.max_rel_error) {
                    if (!cfg.lossless_fallback) {
                        out_wire.clear();
                        return static_cast<int32_t>(KvxStatus::ErrorBudgetUnsatisfiable);
                    }
                    mode = kHeadRaw;
                }
            }

            if (mode == kHeadRaw) {
                recon.assign(cur, cur + per_head);
                rel = 0.0;
                sse = 0.0;
                energy = 0.0;
                for (size_t i = 0; i < per_head; ++i) energy += static_cast<double>(cur[i]) * static_cast<double>(cur[i]);
                scale_bytes = 0;
                code_bytes = 0;
                param_bytes = 0;
                raw_bytes = static_cast<uint64_t>(per_head) * sizeof(float);
                rank_used = 0;
                any_raw = true;
            }

            std::memcpy(cur_decoded.data() + off, recon.data(), sizeof(float) * per_head);

            payload.push_back(mode);
            payload.push_back(0);
            push_u16(payload, 0);
            if (mode == kHeadPredictor && plan.scope == kScopeHead) push_core(payload, hp.core);
            if (mode == kHeadPredictor) {
                for (uint32_t d = 0; d < dim; ++d) push_f32(payload, hp.bias[d]);
            }
            if (mode == kHeadRaw) {
                append_raw_head(payload, cur, per_head);
            } else {
                payload.insert(payload.end(), qbytes.begin(), qbytes.end());
            }

            hs.mode = static_cast<KvxHeadMode>(mode);
            hs.rank = rank_used;
            hs.rel_frobenius_error = rel;
            hs.predictor_param_bytes = param_bytes;
            hs.residual_code_bytes = code_bytes;
            hs.scale_bytes = scale_bytes;
            hs.raw_bytes = raw_bytes;
            hs.ood_fallback = ood;
            st.heads.push_back(hs);

            if (mode == kHeadPredictor) ++ls.predictor_heads;
            else if (mode == kHeadRaw) ++ls.raw_heads;
            else ++ls.independent_heads;
            if (mode == kHeadPredictor) any_predictor = true;
            if (ood) ++ls.ood_fallback_heads;
            ls.predictor_param_bytes += param_bytes;
            st.predictor_param_bytes += param_bytes;
            ls.residual_code_bytes += code_bytes;
            ls.scale_bytes += scale_bytes;

            layer_rel_sum += rel;
            ++layer_heads;
            max_head_rel = std::max(max_head_rel, rel);
            max_abs = std::max(max_abs, head_max_abs);
            total_sse += sse;
            total_energy += energy;
        }

        ls.mean_rel_error = layer_heads > 0 ? layer_rel_sum / layer_heads : 0.0;
        prev_decoded.swap(cur_decoded);
        cur_decoded.assign(layer_elems, 0.0f);

        if (payload.size() > kKvxMaxPayloadBytes) {
            out_wire.clear();
            return static_cast<int32_t>(KvxStatus::SizeOverflow);
        }
    }

    for (const KvxHeadStats & hs : st.heads) {
        if (hs.mode == KvxHeadMode::Predictor) ++st.predictor_heads;
        else if (hs.mode == KvxHeadMode::LosslessRaw) ++st.raw_heads;
        else ++st.independent_heads;
        if (hs.ood_fallback) ++st.ood_fallback_heads;
        st.residual_code_bytes += hs.residual_code_bytes;
        st.scale_bytes += hs.scale_bytes;
        st.raw_fallback_bytes += hs.raw_bytes;
    }

    st.wire_bytes = kKvxHeaderBytes + payload.size();
    st.memory_ratio = st.raw_bytes > 0
            ? static_cast<double>(st.wire_bytes) / static_cast<double>(st.raw_bytes) : 1.0;
    st.compression_ratio = st.wire_bytes > 0
            ? static_cast<double>(st.raw_bytes) / static_cast<double>(st.wire_bytes) : 1.0;
    st.rel_frobenius_error = total_energy > 0.0
            ? std::sqrt(total_sse / total_energy) : (total_sse > 0.0 ? kInf : 0.0);
    st.max_head_rel_error = max_head_rel;
    st.max_abs_error = max_abs;
    st.budget_ok = max_head_rel <= cfg.max_rel_error;
    st.has_raw_fallback = st.raw_heads > 0;
    st.all_lossless_raw = st.raw_heads == static_cast<uint32_t>(st.heads.size());
    for (const KvxLayerStats & ls : st.layers) {
        if (ls.predictor_heads == 0) continue;
        ++st.layers_with_predictor;
        if (ls.scope == KvxPredictorScope::SharedAcrossHeads) ++st.shared_predictor_layers;
        if (ls.scope == KvxPredictorScope::PerHead) ++st.per_head_predictor_layers;
    }

    // Assemble the wire.
    std::vector<uint8_t> header(kKvxHeaderBytes, 0);
    std::memcpy(header.data(), kKvxMagic, 4);
    header[4] = static_cast<uint8_t>(kKvxVersion & 0xFFu);
    header[5] = static_cast<uint8_t>((kKvxVersion >> 8) & 0xFFu);
    header[6] = kKvxCodecClassical;
    uint8_t flags = 0;
    if (cfg.rotate_residual) flags |= kFlagRotated;
    if (any_predictor) flags |= kFlagPredictor;
    if (any_raw) flags |= kFlagRaw;
    header[7] = flags;
    write_u32(header.data() + 8, num_layers);
    write_u32(header.data() + 12, num_heads);
    write_u32(header.data() + 16, tokens);
    write_u32(header.data() + 20, dim);
    header[24] = static_cast<uint8_t>(cfg.bits);
    write_u32(header.data() + 28, cfg.block_size);
    {
        float budget = static_cast<float>(cfg.max_rel_error);
        uint32_t bits = 0;
        std::memcpy(&bits, &budget, sizeof(bits));
        write_u32(header.data() + 32, bits);
    }
    write_u32(header.data() + 36, static_cast<uint32_t>(payload.size()));

    uint64_t checksum = fnv1a64(kFnvOffsetBasis, header.data(), 40);
    checksum = fnv1a64(checksum, payload.data(), payload.size());
    write_u64(header.data() + 40, checksum);

    Sha256 sha;
    sha.init();
    sha.update(header.data(), 48);
    sha.update(payload.data(), payload.size());
    const std::array<uint8_t, 32> digest = sha.final();
    std::memcpy(header.data() + 48, digest.data(), 32);

    out_wire = header;
    out_wire.insert(out_wire.end(), payload.begin(), payload.end());

    if (stats != nullptr) *stats = st;
    return static_cast<int32_t>(KvxStatus::Ok);
}

int32_t kv_cross_layer_compress_independent(
        const float               * blocks,
        uint32_t                    num_layers,
        uint32_t                    num_heads,
        uint32_t                    tokens,
        uint32_t                    dim,
        const KvCrossLayerConfig  & cfg,
        uint32_t                    bits,
        uint32_t                    block_size,
        std::vector<uint8_t>      & out_wire,
        KvCrossLayerStats         * stats) {
    out_wire.clear();
    if (!kv_cross_layer_config_valid(cfg)) return static_cast<int32_t>(KvxStatus::ConfigInvalid);
    if (bits < kKvxMinBits || bits > kKvxMaxBits) return static_cast<int32_t>(KvxStatus::ConfigInvalid);
    if (block_size < 1 || block_size > kKvxMaxBlockSize) {
        return static_cast<int32_t>(KvxStatus::ConfigInvalid);
    }
    if (cfg.rotate_residual && !is_pow2(block_size)) {
        return static_cast<int32_t>(KvxStatus::ConfigInvalid);
    }

    EncodeArgs args;
    args.blocks = blocks;
    args.layers = num_layers;
    args.heads = num_heads;
    args.tokens = tokens;
    args.dim = dim;
    args.bits = bits;
    args.block = block_size;
    args.rotate = cfg.rotate_residual;
    const KvxStatus checked = validate_encode_args(args);
    if (checked != KvxStatus::Ok) return static_cast<int32_t>(checked);

    // Reuse the main encoder with an independent-only configuration: no
    // predictor scopes can be selected when both scopes are disabled.
    KvCrossLayerConfig indep = cfg;
    indep.bits = bits;
    indep.block_size = block_size;
    indep.allow_shared_predictor = false;
    indep.allow_per_head_predictor = false;
    return kv_cross_layer_compress(blocks, num_layers, num_heads, tokens, dim, indep,
                                   out_wire, stats);
}

// -----------------------------------------------------------------------------
// Decompress
// -----------------------------------------------------------------------------

int32_t kv_cross_layer_decompress(
        const uint8_t        * wire,
        size_t                 wire_len,
        std::vector<float>   & out_blocks,
        uint32_t             * out_num_layers,
        uint32_t             * out_num_heads,
        uint32_t             * out_tokens,
        uint32_t             * out_dim,
        KvCrossLayerStats    * stats) {
    out_blocks.clear();
    WireHeader h;
    const KvxStatus parsed = parse_header(wire, wire_len, h);
    if (parsed != KvxStatus::Ok) return static_cast<int32_t>(parsed);

    const size_t per_head = static_cast<size_t>(h.tokens) * h.dim;
    const size_t layer_elems = per_head * h.heads;
    const size_t total = layer_elems * h.layers;
    out_blocks.assign(total, 0.0f);

    const bool rotate = (h.flags & kFlagRotated) != 0;
    const uint8_t * payload = wire + kKvxHeaderBytes;
    const size_t payload_len = static_cast<size_t>(h.payload_bytes);
    size_t pos = 0;

    KvCrossLayerStats st;
    st.num_layers = h.layers;
    st.num_heads = h.heads;
    st.tokens = h.tokens;
    st.dim = h.dim;
    st.bits = h.bits;
    st.block_size = h.block;
    st.rotated = rotate;
    st.has_error_metrics = false;
    st.raw_bytes = static_cast<uint64_t>(total) * sizeof(float);
    st.wire_bytes = wire_len;
    st.memory_ratio = st.raw_bytes > 0
            ? static_cast<double>(st.wire_bytes) / static_cast<double>(st.raw_bytes) : 1.0;
    st.compression_ratio = st.wire_bytes > 0
            ? static_cast<double>(st.raw_bytes) / static_cast<double>(st.wire_bytes) : 1.0;
    st.layers.resize(h.layers);
    st.heads.reserve(static_cast<size_t>(h.layers) * h.heads);

    bool saw_predictor = false;
    bool saw_raw = false;
    std::vector<float> yhat_scratch;

    for (uint32_t l = 0; l < h.layers; ++l) {
        if (!take(pos, payload_len, 4)) return static_cast<int32_t>(KvxStatus::TruncatedWire);
        const uint8_t scope = payload[pos - 4];
        if (scope > kScopeHead) return static_cast<int32_t>(KvxStatus::MalformedPayload);
        if (payload[pos - 3] != 0 || payload[pos - 2] != 0 || payload[pos - 1] != 0) {
            return static_cast<int32_t>(KvxStatus::MalformedPayload);
        }

        KvxLayerStats & ls = st.layers[l];
        ls.layer = l;
        ls.scope = static_cast<KvxPredictorScope>(scope);

        PredictorCore shared_core;
        if (scope == kScopeShared) {
            const KvxStatus s = read_core(payload, payload_len, pos, h.dim, shared_core);
            if (s != KvxStatus::Ok) return static_cast<int32_t>(s);
            ls.shared_rank = shared_core.rank;
            ls.predictor_param_bytes += 4ULL + 2ULL * h.dim * shared_core.rank * sizeof(float);
            st.predictor_param_bytes += 4ULL + 2ULL * h.dim * shared_core.rank * sizeof(float);
            saw_predictor = true;
        }

        for (uint32_t hd = 0; hd < h.heads; ++hd) {
            if (!take(pos, payload_len, 4)) return static_cast<int32_t>(KvxStatus::TruncatedWire);
            const uint8_t mode = payload[pos - 4];
            if (mode > kHeadRaw) return static_cast<int32_t>(KvxStatus::MalformedPayload);
            if (payload[pos - 3] != 0 || payload[pos - 2] != 0 || payload[pos - 1] != 0) {
                return static_cast<int32_t>(KvxStatus::MalformedPayload);
            }

            PredictorCore head_core;
            std::vector<float> bias;
            uint32_t rank = 0;
            if (mode == kHeadPredictor) {
                if (scope == kScopeNone) return static_cast<int32_t>(KvxStatus::MalformedPayload);
                if (l == 0) return static_cast<int32_t>(KvxStatus::MalformedPayload);
                if (scope == kScopeHead) {
                    const KvxStatus s = read_core(payload, payload_len, pos, h.dim, head_core);
                    if (s != KvxStatus::Ok) return static_cast<int32_t>(s);
                    rank = head_core.rank;
                } else {
                    rank = shared_core.rank;
                }
                const KvxStatus s = read_bias(payload, payload_len, pos, h.dim, bias);
                if (s != KvxStatus::Ok) return static_cast<int32_t>(s);
                saw_predictor = true;
            }

            const size_t off = static_cast<size_t>(l) * layer_elems + static_cast<size_t>(hd) * per_head;
            KvxHeadStats hs;
            hs.layer = l;
            hs.head = hd;
            hs.mode = static_cast<KvxHeadMode>(mode);
            hs.rank = rank;
            hs.bits = h.bits;

            if (mode == kHeadRaw) {
                const size_t bytes = per_head * sizeof(float);
                if (!take(pos, payload_len, bytes)) return static_cast<int32_t>(KvxStatus::TruncatedWire);
                for (size_t i = 0; i < per_head; ++i) {
                    const float v = read_f32(payload + pos - bytes + i * 4);
                    if (!std::isfinite(v)) return static_cast<int32_t>(KvxStatus::NonFiniteDecoded);
                    out_blocks[off + i] = v;
                }
                hs.raw_bytes = bytes;
                ++ls.raw_heads;
                saw_raw = true;
            } else {
                const uint64_t expected = quant_matrix_bytes(per_head, h.block, h.bits);
                if (expected > static_cast<uint64_t>(payload_len - pos)) {
                    return static_cast<int32_t>(KvxStatus::TruncatedWire);
                }
                std::vector<float> decoded;
                size_t consumed = 0;
                const KvxStatus s = dequantize_matrix(payload + pos, payload_len - pos, per_head,
                                                      h.bits, h.block, rotate, decoded, consumed);
                if (s != KvxStatus::Ok) return static_cast<int32_t>(s);
                pos += consumed;

                if (mode == kHeadPredictor) {
                    const PredictorCore & core = scope == kScopeShared ? shared_core : head_core;
                    const float * prev = out_blocks.data() + off - layer_elems;
                    apply_core(core, bias, prev, h.tokens, h.dim, yhat_scratch);
                    for (size_t i = 0; i < per_head; ++i) {
                        const float v = yhat_scratch[i] + decoded[i];
                        if (!std::isfinite(v)) return static_cast<int32_t>(KvxStatus::NonFiniteDecoded);
                        out_blocks[off + i] = v;
                    }
                    hs.predictor_param_bytes = (scope == kScopeHead
                            ? 4ULL + 2ULL * h.dim * rank * sizeof(float) : 0ULL) + h.dim * sizeof(float);
                    ++ls.predictor_heads;
                } else {
                    for (size_t i = 0; i < per_head; ++i) {
                        const float v = decoded[i];
                        if (!std::isfinite(v)) return static_cast<int32_t>(KvxStatus::NonFiniteDecoded);
                        out_blocks[off + i] = v;
                    }
                    ++ls.independent_heads;
                }
                hs.scale_bytes = ceil_div(per_head, h.block) * 4;
                hs.residual_code_bytes = consumed - hs.scale_bytes;
                ls.residual_code_bytes += hs.residual_code_bytes;
                ls.scale_bytes += hs.scale_bytes;
            }
            st.heads.push_back(hs);
            ls.predictor_param_bytes += hs.predictor_param_bytes;
        }
    }

    if (pos != payload_len) return static_cast<int32_t>(KvxStatus::MalformedPayload);
    if (saw_predictor != ((h.flags & kFlagPredictor) != 0)) {
        return static_cast<int32_t>(KvxStatus::MalformedPayload);
    }
    if (saw_raw != ((h.flags & kFlagRaw) != 0)) {
        return static_cast<int32_t>(KvxStatus::MalformedPayload);
    }

    for (const KvxHeadStats & hs : st.heads) {
        if (hs.mode == KvxHeadMode::Predictor) ++st.predictor_heads;
        else if (hs.mode == KvxHeadMode::LosslessRaw) ++st.raw_heads;
        else ++st.independent_heads;
        st.predictor_param_bytes += hs.predictor_param_bytes;
    }
    st.has_raw_fallback = st.raw_heads > 0;
    st.all_lossless_raw = st.raw_heads == static_cast<uint32_t>(st.heads.size());
    // No reference signal exists at decode time: errors stay NaN (not measured).

    if (out_num_layers != nullptr) *out_num_layers = h.layers;
    if (out_num_heads != nullptr) *out_num_heads = h.heads;
    if (out_tokens != nullptr) *out_tokens = h.tokens;
    if (out_dim != nullptr) *out_dim = h.dim;
    if (stats != nullptr) *stats = st;
    return static_cast<int32_t>(KvxStatus::Ok);
}

// -----------------------------------------------------------------------------
// Equal-bits comparison
// -----------------------------------------------------------------------------

int32_t kv_cross_layer_compare_independent(
        const float               * blocks,
        uint32_t                    num_layers,
        uint32_t                    num_heads,
        uint32_t                    tokens,
        uint32_t                    dim,
        const KvCrossLayerConfig  & cfg,
        KvCrossLayerComparison    * comparison) {
    if (comparison == nullptr) return static_cast<int32_t>(KvxStatus::InvalidArgument);
    *comparison = KvCrossLayerComparison();
    if (!kv_cross_layer_config_valid(cfg)) return static_cast<int32_t>(KvxStatus::ConfigInvalid);

    std::vector<uint8_t> pred_wire;
    KvCrossLayerStats pred_stats;
    const int32_t rc = kv_cross_layer_compress(blocks, num_layers, num_heads, tokens, dim, cfg,
                                              pred_wire, &pred_stats);
    if (rc != 0) return rc;

    std::vector<uint8_t> indep_wire;
    KvCrossLayerStats indep_stats;
    const int32_t rc2 = kv_cross_layer_compress_independent(
            blocks, num_layers, num_heads, tokens, dim, cfg, cfg.bits, cfg.block_size,
            indep_wire, &indep_stats);
    if (rc2 != 0) return rc2;

    std::vector<float> pred_decoded;
    if (kv_cross_layer_decompress(pred_wire.data(), pred_wire.size(), pred_decoded) != 0) {
        return static_cast<int32_t>(KvxStatus::MalformedPayload);
    }
    std::vector<float> indep_decoded;
    if (kv_cross_layer_decompress(indep_wire.data(), indep_wire.size(), indep_decoded) != 0) {
        return static_cast<int32_t>(KvxStatus::MalformedPayload);
    }

    uint64_t elements = 0;
    if (!compute_elements(num_layers, num_heads, tokens, dim, elements)) {
        return static_cast<int32_t>(KvxStatus::SizeOverflow);
    }
    double maxa = 0.0;
    const double pred_err = rel_frobenius(blocks, pred_decoded.data(), static_cast<size_t>(elements), maxa);
    const double indep_err = rel_frobenius(blocks, indep_decoded.data(), static_cast<size_t>(elements), maxa);

    comparison->valid = true;
    comparison->predictor_wire_bytes = pred_wire.size();
    comparison->predictor_param_bytes = pred_stats.predictor_param_bytes;
    comparison->predictor_heads = pred_stats.predictor_heads;
    comparison->predictor_layers = pred_stats.layers_with_predictor;
    comparison->predictor_rel_error = pred_err;
    comparison->independent_wire_bytes = indep_wire.size();
    comparison->independent_bits = cfg.bits;
    comparison->independent_block_size = cfg.block_size;
    comparison->independent_rel_error = indep_err;
    comparison->equal_bits = true;
    comparison->byte_overhead_ratio = indep_wire.size() > 0
            ? static_cast<double>(pred_wire.size()) / static_cast<double>(indep_wire.size()) - 1.0
            : 0.0;
    comparison->error_reduction = indep_err - pred_err;
    comparison->predictor_wins = pred_err < indep_err;
    return 0;
}

// -----------------------------------------------------------------------------
// Receipt / digest / execution class
// -----------------------------------------------------------------------------

KvCrossLayerReceipt kv_cross_layer_receipt(const uint8_t * wire, size_t wire_len) {
    KvCrossLayerReceipt receipt;
    WireHeader h;
    if (parse_header(wire, wire_len, h) != KvxStatus::Ok) return receipt;

    uint64_t elements = 0;
    if (!compute_elements(h.layers, h.heads, h.tokens, h.dim, elements)) return receipt;

    receipt.valid = true;
    receipt.num_layers = h.layers;
    receipt.num_heads = h.heads;
    receipt.tokens = h.tokens;
    receipt.dim = h.dim;
    receipt.bits = h.bits;
    receipt.raw_bytes = elements * sizeof(float);
    receipt.wire_bytes = wire_len;
    receipt.checksum = read_u64(wire + 40);
    const std::array<uint8_t, 32> digest = sha256_bytes(wire, wire_len);
    std::memcpy(receipt.digest, digest.data(), 32);
    receipt.sha256_hex = kv_cross_layer_digest_hex(receipt.digest);
    return receipt;
}

std::string kv_cross_layer_digest_hex(const uint8_t digest[32]) {
    static const char * kHex = "0123456789abcdef";
    std::string out;
    out.reserve(64);
    for (int i = 0; i < 32; ++i) {
        out.push_back(kHex[(digest[i] >> 4) & 0x0F]);
        out.push_back(kHex[digest[i] & 0x0F]);
    }
    return out;
}

std::string kv_cross_layer_receipt_canonical(const KvCrossLayerReceipt & receipt) {
    if (!receipt.valid) return "kvx-receipt/v1 valid=false";
    return "kvx-receipt/v1 codec=cross-layer classical"
           " layers=" + std::to_string(receipt.num_layers) +
           " heads=" + std::to_string(receipt.num_heads) +
           " tokens=" + std::to_string(receipt.tokens) +
           " dim=" + std::to_string(receipt.dim) +
           " bits=" + std::to_string(receipt.bits) +
           " raw=" + std::to_string(receipt.raw_bytes) +
           " wire=" + std::to_string(receipt.wire_bytes) +
           " checksum=" + std::to_string(receipt.checksum) +
           " sha256=" + receipt.sha256_hex;
}

const char * kv_cross_layer_execution_class() { return "CLASSICAL_CPU"; }

} // namespace kvx
} // namespace cyber_llama
