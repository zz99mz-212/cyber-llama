// Clean-room deterministic tensor-train (TT / matrix-product-state) KV tensor
// codec (R216). Classical CPU only; C++17 standard library only.

#include "cyber_llama/kv_tensor_train_codec.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

namespace cyber_llama {
namespace kvtensor {

namespace {

// -----------------------------------------------------------------------------
// Little-endian helpers
// -----------------------------------------------------------------------------

inline uint16_t rd_u16(const uint8_t * p) noexcept {
    return static_cast<uint16_t>(p[0]) |
           static_cast<uint16_t>(static_cast<uint16_t>(p[1]) << 8);
}

inline uint32_t rd_u32(const uint8_t * p) noexcept {
    return static_cast<uint32_t>(p[0]) |
           (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) |
           (static_cast<uint32_t>(p[3]) << 24);
}

inline uint64_t rd_u64(const uint8_t * p) noexcept {
    return static_cast<uint64_t>(rd_u32(p)) |
           (static_cast<uint64_t>(rd_u32(p + 4)) << 32);
}

inline float rd_f32(const uint8_t * p) noexcept {
    const uint32_t b = rd_u32(p);
    float f = 0.0f;
    std::memcpy(&f, &b, sizeof(f));
    return f;
}

inline void wr_u16(uint8_t * p, uint16_t v) noexcept {
    p[0] = static_cast<uint8_t>(v & 0xFFu);
    p[1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
}

inline void wr_u32(uint8_t * p, uint32_t v) noexcept {
    p[0] = static_cast<uint8_t>(v & 0xFFu);
    p[1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
    p[2] = static_cast<uint8_t>((v >> 16) & 0xFFu);
    p[3] = static_cast<uint8_t>((v >> 24) & 0xFFu);
}

inline void wr_u64(uint8_t * p, uint64_t v) noexcept {
    wr_u32(p, static_cast<uint32_t>(v & 0xFFFFFFFFull));
    wr_u32(p + 4, static_cast<uint32_t>((v >> 32) & 0xFFFFFFFFull));
}

inline void wr_f32(uint8_t * p, float f) noexcept {
    uint32_t b = 0;
    std::memcpy(&b, &f, sizeof(b));
    wr_u32(p, b);
}

void append_u16(std::vector<uint8_t> & b, uint16_t v) {
    b.push_back(static_cast<uint8_t>(v & 0xFFu));
    b.push_back(static_cast<uint8_t>((v >> 8) & 0xFFu));
}

void append_u32(std::vector<uint8_t> & b, uint32_t v) {
    append_u16(b, static_cast<uint16_t>(v & 0xFFFFu));
    append_u16(b, static_cast<uint16_t>((v >> 16) & 0xFFFFu));
}

void append_u64(std::vector<uint8_t> & b, uint64_t v) {
    append_u32(b, static_cast<uint32_t>(v & 0xFFFFFFFFull));
    append_u32(b, static_cast<uint32_t>((v >> 32) & 0xFFFFFFFFull));
}

void append_f32(std::vector<uint8_t> & b, float f) {
    uint32_t bits = 0;
    std::memcpy(&bits, &f, sizeof(bits));
    append_u32(b, bits);
}

void append_double(std::vector<uint8_t> & b, double d) {
    uint64_t bits = 0;
    std::memcpy(&bits, &d, sizeof(bits));
    append_u64(b, bits);
}

void append_bytes(std::vector<uint8_t> & b, const uint8_t * data, size_t n) {
    if (n != 0) b.insert(b.end(), data, data + n);
}

// -----------------------------------------------------------------------------
// SHA-256 / FNV-1a
// -----------------------------------------------------------------------------

inline uint32_t rotr32(uint32_t x, uint32_t n) noexcept {
    return (x >> n) | (x << (32u - n));
}

struct Sha256Ctx {
    uint32_t h[8];
    uint64_t total_bytes;
    uint8_t buf[64];
    size_t buf_len;

    void init() noexcept {
        h[0] = 0x6a09e667u; h[1] = 0xbb67ae85u;
        h[2] = 0x3c6ef372u; h[3] = 0xa54ff53au;
        h[4] = 0x510e527fu; h[5] = 0x9b05688cu;
        h[6] = 0x1f83d9abu; h[7] = 0x5be0cd19u;
        total_bytes = 0;
        buf_len = 0;
        std::memset(buf, 0, sizeof(buf));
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
            0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u
        };
        uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            w[i] = (static_cast<uint32_t>(block[i * 4]) << 24) |
                   (static_cast<uint32_t>(block[i * 4 + 1]) << 16) |
                   (static_cast<uint32_t>(block[i * 4 + 2]) << 8) |
                   static_cast<uint32_t>(block[i * 4 + 3]);
        }
        for (int i = 16; i < 64; ++i) {
            const uint32_t s0 = rotr32(w[i - 15], 7) ^ rotr32(w[i - 15], 18) ^ (w[i - 15] >> 3);
            const uint32_t s1 = rotr32(w[i - 2], 17) ^ rotr32(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = h[0], b = h[1], c = h[2], d = h[3];
        uint32_t e = h[4], f = h[5], g = h[6], hh = h[7];
        for (int i = 0; i < 64; ++i) {
            const uint32_t S1 = rotr32(e, 6) ^ rotr32(e, 11) ^ rotr32(e, 25);
            const uint32_t ch = (e & f) ^ ((~e) & g);
            const uint32_t temp1 = hh + S1 + ch + k[i] + w[i];
            const uint32_t S0 = rotr32(a, 2) ^ rotr32(a, 13) ^ rotr32(a, 22);
            const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t temp2 = S0 + maj;
            hh = g; g = f; f = e; e = d + temp1;
            d = c; c = b; b = a; a = temp1 + temp2;
        }
        h[0] += a; h[1] += b; h[2] += c; h[3] += d;
        h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
    }

    void update(const uint8_t * data, size_t len) noexcept {
        if (len == 0) return;
        total_bytes += static_cast<uint64_t>(len);
        size_t off = 0;
        if (buf_len != 0) {
            const size_t need = 64 - buf_len;
            const size_t take = (len < need) ? len : need;
            std::memcpy(buf + buf_len, data, take);
            buf_len += take;
            off += take;
            if (buf_len == 64) {
                transform(buf);
                buf_len = 0;
            }
        }
        while (len - off >= 64) {
            transform(data + off);
            off += 64;
        }
        if (off < len) {
            const size_t rem = len - off;
            std::memcpy(buf, data + off, rem);
            buf_len = rem;
        }
    }

    void final(uint8_t out[32]) noexcept {
        const uint64_t bit_len = total_bytes * 8ull;
        uint8_t pad[72];
        std::memset(pad, 0, sizeof(pad));
        pad[0] = 0x80u;
        const size_t pad_len = (buf_len < 56) ? (56 - buf_len) : (120 - buf_len);
        update(pad, pad_len);
        // update() advanced total_bytes for padding; length is pre-padding value.
        uint8_t len_be[8];
        for (int i = 0; i < 8; ++i) {
            len_be[i] = static_cast<uint8_t>((bit_len >> (56 - 8 * i)) & 0xFFu);
        }
        // Feed the length block directly without counting it.
        size_t off = 0;
        if (buf_len != 0) {
            const size_t need = 64 - buf_len;
            std::memcpy(buf + buf_len, len_be, need);
            transform(buf);
            buf_len = 0;
            off = need;
        }
        if (off < 8) {
            std::memset(buf, 0, 64);
            std::memcpy(buf, len_be + off, 8 - off);
            transform(buf);
            buf_len = 0;
        }
        for (int i = 0; i < 8; ++i) {
            out[i * 4] = static_cast<uint8_t>((h[i] >> 24) & 0xFFu);
            out[i * 4 + 1] = static_cast<uint8_t>((h[i] >> 16) & 0xFFu);
            out[i * 4 + 2] = static_cast<uint8_t>((h[i] >> 8) & 0xFFu);
            out[i * 4 + 3] = static_cast<uint8_t>(h[i] & 0xFFu);
        }
    }
};

void sha256_parts(const uint8_t * a, size_t alen, const uint8_t * b, size_t blen,
                  uint8_t out[32]) noexcept {
    Sha256Ctx ctx;
    ctx.init();
    ctx.update(a, alen);
    ctx.update(b, blen);
    ctx.final(out);
}

void fnv_update(uint64_t & h, const uint8_t * data, size_t n) noexcept {
    for (size_t i = 0; i < n; ++i) {
        h ^= static_cast<uint64_t>(data[i]);
        h *= 1099511628211ull;
    }
}

// -----------------------------------------------------------------------------
// Deterministic compact SVD via one-sided Jacobi on columns
// -----------------------------------------------------------------------------

struct SvdResult {
    uint32_t rows = 0;
    uint32_t cols = 0;
    uint32_t k = 0;
    // Column-major factors: u[col*rows + row], v[col*cols + row].
    std::vector<double> u;
    std::vector<double> s;
    std::vector<double> v;
};

bool all_finite_double(const std::vector<double> & v) noexcept {
    for (double x : v) {
        if (!std::isfinite(x)) return false;
    }
    return true;
}

// Input a is row-major [rows, cols]. Returns compact SVD with singular values
// sorted descending (ties broken by source column index ascending).
bool jacobi_svd(const std::vector<double> & a, uint32_t rows, uint32_t cols,
                uint32_t max_sweeps, double tol, SvdResult & out) {
    out = SvdResult{};
    if (rows == 0 || cols == 0) return false;
    if (a.size() != static_cast<size_t>(rows) * cols) return false;

    const bool transposed = rows < cols;
    const uint32_t m = transposed ? cols : rows;
    const uint32_t n = transposed ? rows : cols;
    const uint32_t k = n; // min(rows, cols) since m >= n

    std::vector<double> work(static_cast<size_t>(m) * n, 0.0);
    if (!transposed) {
        for (uint32_t j = 0; j < n; ++j) {
            for (uint32_t i = 0; i < m; ++i) {
                work[static_cast<size_t>(j) * m + i] =
                    a[static_cast<size_t>(i) * cols + j];
            }
        }
    } else {
        // B = A^T: B[i,j] = A[j,i], B has rows=cols, cols=rows.
        for (uint32_t j = 0; j < n; ++j) {
            for (uint32_t i = 0; i < m; ++i) {
                work[static_cast<size_t>(j) * m + i] =
                    a[static_cast<size_t>(j) * cols + i];
            }
        }
    }

    std::vector<double> vwork(static_cast<size_t>(n) * n, 0.0);
    for (uint32_t j = 0; j < n; ++j) vwork[static_cast<size_t>(j) * n + j] = 1.0;

    for (uint32_t sweep = 0; sweep < max_sweeps; ++sweep) {
        bool changed = false;
        for (uint32_t p = 0; p + 1 < n; ++p) {
            for (uint32_t q = p + 1; q < n; ++q) {
                double * wp = work.data() + static_cast<size_t>(p) * m;
                double * wq = work.data() + static_cast<size_t>(q) * m;
                double alpha = 0.0, beta = 0.0, gamma = 0.0;
                for (uint32_t i = 0; i < m; ++i) {
                    alpha += wp[i] * wp[i];
                    beta += wq[i] * wq[i];
                    gamma += wp[i] * wq[i];
                }
                if (alpha <= 0.0 || beta <= 0.0 || gamma == 0.0) continue;
                const double denom = std::sqrt(alpha * beta);
                if (denom <= 0.0) continue;
                if (std::fabs(gamma) <= tol * denom) continue;

                const double zeta = (beta - alpha) / (2.0 * gamma);
                double t = 0.0;
                if (zeta >= 0.0) {
                    t = 1.0 / (zeta + std::sqrt(1.0 + zeta * zeta));
                } else {
                    t = -1.0 / (-zeta + std::sqrt(1.0 + zeta * zeta));
                }
                const double c = 1.0 / std::sqrt(1.0 + t * t);
                const double s = t * c;
                for (uint32_t i = 0; i < m; ++i) {
                    const double x = wp[i];
                    const double y = wq[i];
                    wp[i] = c * x - s * y;
                    wq[i] = s * x + c * y;
                }
                double * vp = vwork.data() + static_cast<size_t>(p) * n;
                double * vq = vwork.data() + static_cast<size_t>(q) * n;
                for (uint32_t i = 0; i < n; ++i) {
                    const double x = vp[i];
                    const double y = vq[i];
                    vp[i] = c * x - s * y;
                    vq[i] = s * x + c * y;
                }
                changed = true;
            }
        }
        if (!changed) break;
    }

    std::vector<double> sigma(n, 0.0);
    for (uint32_t j = 0; j < n; ++j) {
        const double * col = work.data() + static_cast<size_t>(j) * m;
        double acc = 0.0;
        for (uint32_t i = 0; i < m; ++i) acc += col[i] * col[i];
        sigma[j] = std::sqrt(acc);
        if (!std::isfinite(sigma[j])) return false;
    }
    std::vector<uint32_t> order(n);
    for (uint32_t j = 0; j < n; ++j) order[j] = j;
    std::sort(order.begin(), order.end(), [&](uint32_t a_idx, uint32_t b_idx) {
        if (sigma[a_idx] != sigma[b_idx]) return sigma[a_idx] > sigma[b_idx];
        return a_idx < b_idx;
    });

    out.rows = rows;
    out.cols = cols;
    out.k = k;
    out.u.assign(static_cast<size_t>(k) * rows, 0.0);
    out.v.assign(static_cast<size_t>(k) * cols, 0.0);
    out.s.assign(k, 0.0);
    for (uint32_t j = 0; j < k; ++j) {
        const uint32_t src = order[j];
        const double sv = sigma[src];
        out.s[j] = sv;
        if (!transposed) {
            for (uint32_t i = 0; i < rows; ++i) {
                out.u[static_cast<size_t>(j) * rows + i] =
                    (sv > 0.0) ? (work[static_cast<size_t>(src) * m + i] / sv) : 0.0;
            }
            for (uint32_t i = 0; i < cols; ++i) {
                out.v[static_cast<size_t>(j) * cols + i] =
                    vwork[static_cast<size_t>(src) * n + i];
            }
        } else {
            // A = V_B S U_B^T -> U_A = V_B, V_A = U_B.
            for (uint32_t i = 0; i < rows; ++i) {
                out.u[static_cast<size_t>(j) * rows + i] =
                    vwork[static_cast<size_t>(src) * n + i];
            }
            for (uint32_t i = 0; i < cols; ++i) {
                out.v[static_cast<size_t>(j) * cols + i] =
                    (sv > 0.0) ? (work[static_cast<size_t>(src) * m + i] / sv) : 0.0;
            }
        }
    }
    if (!all_finite_double(out.u) || !all_finite_double(out.v) ||
        !all_finite_double(out.s)) {
        return false;
    }
    return true;
}

// -----------------------------------------------------------------------------
// Layout / shape guards
// -----------------------------------------------------------------------------

struct Layout {
    uint8_t mode = kKvTensorModeTensor3D;
    uint32_t d0 = 0, d1 = 0, d2 = 0;
    uint32_t rows = 0, cols = 0;
    uint64_t elements = 0;
    bool matrix = false;
    uint32_t core_count = 0;
};

KvTensorStatus resolve_layout(const KvTensorShape & shape, KvTensorReshape reshape,
                              Layout & L) {
    L = Layout{};
    const uint8_t rsh = static_cast<uint8_t>(reshape);
    if (rsh > 2) return KvTensorStatus::InvalidConfig;

    if (shape.matrix) {
        if (shape.d0 == 0 || shape.d1 == 0) return KvTensorStatus::ShapeMismatch;
        if (shape.d2 > 1) return KvTensorStatus::ShapeMismatch;
        if (reshape == KvTensorReshape::ForceTensor3D) {
            return KvTensorStatus::ShapeMismatch;
        }
        if (shape.d0 > kKvTensorMaxDim || shape.d1 > kKvTensorMaxDim) {
            return KvTensorStatus::ShapeOverflow;
        }
        const uint64_t elements =
            static_cast<uint64_t>(shape.d0) * static_cast<uint64_t>(shape.d1);
        if (elements > kKvTensorMaxElements) return KvTensorStatus::ShapeOverflow;
        L.mode = kKvTensorModeMatrix2D;
        L.d0 = shape.d0;
        L.d1 = shape.d1;
        L.d2 = 1;
        L.rows = shape.d0;
        L.cols = shape.d1;
        L.elements = elements;
        L.matrix = true;
        L.core_count = 2;
        return KvTensorStatus::Ok;
    }

    if (shape.d0 == 0 || shape.d1 == 0 || shape.d2 == 0) {
        return KvTensorStatus::ShapeMismatch;
    }
    if (shape.d0 > kKvTensorMaxDim || shape.d1 > kKvTensorMaxDim ||
        shape.d2 > kKvTensorMaxDim) {
        return KvTensorStatus::ShapeOverflow;
    }
    const uint64_t d0d1 = static_cast<uint64_t>(shape.d0) * shape.d1;
    if (d0d1 > std::numeric_limits<uint32_t>::max()) {
        return KvTensorStatus::ShapeOverflow;
    }
    const uint64_t elements = d0d1 * static_cast<uint64_t>(shape.d2);
    if (elements > kKvTensorMaxElements) return KvTensorStatus::ShapeOverflow;

    L.d0 = shape.d0;
    L.d1 = shape.d1;
    L.d2 = shape.d2;
    L.elements = elements;
    if (reshape == KvTensorReshape::ForceMatrix) {
        L.mode = kKvTensorModeReshapedMatrix;
        L.rows = static_cast<uint32_t>(d0d1);
        L.cols = shape.d2;
        L.matrix = true;
        L.core_count = 2;
    } else {
        L.mode = kKvTensorModeTensor3D;
        L.matrix = false;
        L.core_count = 3;
    }
    return KvTensorStatus::Ok;
}

bool core_counts(const Layout & L, uint32_t rank0, uint32_t rank1,
                 uint64_t counts[3], uint32_t & ncores) {
    counts[0] = 0; counts[1] = 0; counts[2] = 0;
    if (L.matrix) {
        if (rank0 == 0 || rank1 != 0) return false;
        ncores = 2;
        counts[0] = static_cast<uint64_t>(L.rows) * rank0;
        counts[1] = static_cast<uint64_t>(rank0) * L.cols;
        return true;
    }
    if (rank0 == 0 || rank1 == 0) return false;
    ncores = 3;
    counts[0] = static_cast<uint64_t>(L.d0) * rank0;
    counts[1] = static_cast<uint64_t>(rank0) * L.d1 * rank1;
    counts[2] = static_cast<uint64_t>(rank1) * L.d2;
    return true;
}

bool compute_wire_sizes(const Layout & L, uint32_t rank0, uint32_t rank1,
                        uint8_t bits, uint64_t & payload_bytes, uint64_t & wire_bytes) {
    uint64_t counts[3] = {0, 0, 0};
    uint32_t ncores = 0;
    if (!core_counts(L, rank0, rank1, counts, ncores)) return false;
    uint64_t total = 0;
    for (uint32_t i = 0; i < ncores; ++i) total += counts[i];
    if (total > kKvTensorMaxCoreElems) return false;
    if (bits == 0) {
        if (total > (std::numeric_limits<uint64_t>::max() / 4ull)) return false;
        payload_bytes = total * 4ull;
    } else if (bits == 8 || bits == 16) {
        const uint64_t code_bytes = (bits == 8) ? 1ull : 2ull;
        const uint64_t overhead = static_cast<uint64_t>(ncores) * 4ull;
        payload_bytes = overhead + total * code_bytes;
    } else {
        return false;
    }
    if (payload_bytes > kKvTensorMaxPayloadBytes) return false;
    if (payload_bytes > std::numeric_limits<uint64_t>::max() - kKvTensorHeaderBytes) {
        return false;
    }
    wire_bytes = kKvTensorHeaderBytes + payload_bytes;
    return true;
}

// -----------------------------------------------------------------------------
// Core construction / quantization / reconstruction / error
// -----------------------------------------------------------------------------

void build_matrix_cores(const SvdResult & sv, uint32_t rows, uint32_t cols,
                        uint32_t rank, std::vector<float> & c0,
                        std::vector<float> & c1) {
    c0.assign(static_cast<size_t>(rows) * rank, 0.0f);
    c1.assign(static_cast<size_t>(rank) * cols, 0.0f);
    for (uint32_t i = 0; i < rows; ++i) {
        for (uint32_t k = 0; k < rank; ++k) {
            c0[static_cast<size_t>(i) * rank + k] = static_cast<float>(
                sv.u[static_cast<size_t>(k) * rows + i] * sv.s[k]);
        }
    }
    for (uint32_t k = 0; k < rank; ++k) {
        for (uint32_t j = 0; j < cols; ++j) {
            c1[static_cast<size_t>(k) * cols + j] =
                static_cast<float>(sv.v[static_cast<size_t>(k) * cols + j]);
        }
    }
}

void build_tensor_cores(const SvdResult & sv0, uint32_t d0, uint32_t d1, uint32_t d2,
                        uint32_t r0, const SvdResult & sv1, uint32_t r1,
                        std::vector<float> & c0, std::vector<float> & c1,
                        std::vector<float> & c2) {
    c0.assign(static_cast<size_t>(d0) * r0, 0.0f);
    c1.assign(static_cast<size_t>(r0) * d1 * r1, 0.0f);
    c2.assign(static_cast<size_t>(r1) * d2, 0.0f);
    for (uint32_t i = 0; i < d0; ++i) {
        for (uint32_t a = 0; a < r0; ++a) {
            c0[static_cast<size_t>(i) * r0 + a] = static_cast<float>(
                sv0.u[static_cast<size_t>(a) * d0 + i]);
        }
    }
    const uint32_t rows1 = r0 * d1;
    for (uint32_t a = 0; a < r0; ++a) {
        for (uint32_t j = 0; j < d1; ++j) {
            const uint32_t row = a * d1 + j;
            for (uint32_t b = 0; b < r1; ++b) {
                c1[(static_cast<size_t>(a) * d1 + j) * r1 + b] = static_cast<float>(
                    sv1.u[static_cast<size_t>(b) * rows1 + row] * sv1.s[b]);
            }
        }
    }
    for (uint32_t b = 0; b < r1; ++b) {
        for (uint32_t k = 0; k < d2; ++k) {
            c2[static_cast<size_t>(b) * d2 + k] =
                static_cast<float>(sv1.v[static_cast<size_t>(b) * d2 + k]);
        }
    }
}

void quantize_core(const std::vector<float> & src, uint8_t bits,
                   float & scale_out, std::vector<int32_t> & codes_out) {
    const int32_t qmax = (bits == 8) ? 127 : 32767;
    double max_abs = 0.0;
    for (float x : src) {
        const double a = std::fabs(static_cast<double>(x));
        if (a > max_abs) max_abs = a;
    }
    if (max_abs == 0.0) {
        scale_out = 0.0f;
        codes_out.assign(src.size(), 0);
        return;
    }
    scale_out = static_cast<float>(max_abs / static_cast<double>(qmax));
    if (!(scale_out > 0.0f) || !std::isfinite(scale_out)) {
        scale_out = 0.0f;
        codes_out.assign(src.size(), 0);
        return;
    }
    codes_out.resize(src.size());
    for (size_t i = 0; i < src.size(); ++i) {
        const double q = static_cast<double>(src[i]) / static_cast<double>(scale_out);
        long long c = std::llround(q);
        if (c > qmax) c = qmax;
        if (c < -qmax) c = -qmax;
        codes_out[i] = static_cast<int32_t>(c);
    }
}

void dequantize_core(const std::vector<int32_t> & codes, float scale,
                     std::vector<float> & out) {
    out.resize(codes.size());
    for (size_t i = 0; i < codes.size(); ++i) {
        out[i] = static_cast<float>(
            static_cast<double>(scale) * static_cast<double>(codes[i]));
    }
}

void reconstruct_matrix_impl(const float * c0, const float * c1,
                             uint32_t rows, uint32_t cols, uint32_t rank,
                             std::vector<float> & out) {
    out.assign(static_cast<size_t>(rows) * cols, 0.0f);
    for (uint32_t i = 0; i < rows; ++i) {
        for (uint32_t j = 0; j < cols; ++j) {
            double acc = 0.0;
            for (uint32_t k = 0; k < rank; ++k) {
                acc += static_cast<double>(c0[static_cast<size_t>(i) * rank + k]) *
                       static_cast<double>(c1[static_cast<size_t>(k) * cols + j]);
            }
            out[static_cast<size_t>(i) * cols + j] = static_cast<float>(acc);
        }
    }
}

void reconstruct_tensor_impl(const float * g0, const float * g1, const float * g2,
                             uint32_t d0, uint32_t d1, uint32_t d2,
                             uint32_t r0, uint32_t r1,
                             std::vector<float> & out) {
    out.assign(static_cast<size_t>(d0) * d1 * d2, 0.0f);
    std::vector<double> tmp(static_cast<size_t>(d0) * d1 * r1, 0.0);
    for (uint32_t i = 0; i < d0; ++i) {
        for (uint32_t j = 0; j < d1; ++j) {
            for (uint32_t b = 0; b < r1; ++b) {
                double acc = 0.0;
                for (uint32_t a = 0; a < r0; ++a) {
                    acc += static_cast<double>(g0[static_cast<size_t>(i) * r0 + a]) *
                           static_cast<double>(
                               g1[(static_cast<size_t>(a) * d1 + j) * r1 + b]);
                }
                tmp[(static_cast<size_t>(i) * d1 + j) * r1 + b] = acc;
            }
        }
    }
    for (uint32_t i = 0; i < d0; ++i) {
        for (uint32_t j = 0; j < d1; ++j) {
            for (uint32_t k = 0; k < d2; ++k) {
                double acc = 0.0;
                for (uint32_t b = 0; b < r1; ++b) {
                    acc += tmp[(static_cast<size_t>(i) * d1 + j) * r1 + b] *
                           static_cast<double>(g2[static_cast<size_t>(b) * d2 + k]);
                }
                out[(static_cast<size_t>(i) * d1 + j) * d2 + k] =
                    static_cast<float>(acc);
            }
        }
    }
}

void measure_error(const float * a, const std::vector<float> & b, uint64_t n,
                   double & rel_frob, double & max_abs) {
    double se = 0.0, sa = 0.0, ma = 0.0;
    for (uint64_t i = 0; i < n; ++i) {
        const double x = static_cast<double>(a[i]);
        const double y = static_cast<double>(b[i]);
        const double d = x - y;
        se += d * d;
        sa += x * x;
        const double ad = std::fabs(d);
        if (ad > ma) ma = ad;
    }
    const double en = std::sqrt(se);
    const double an = std::sqrt(sa);
    if (an > 0.0) {
        rel_frob = en / an;
    } else {
        rel_frob = (en == 0.0) ? 0.0 : std::numeric_limits<double>::infinity();
    }
    max_abs = ma;
}

bool evaluate_cores_error(const Layout & L, const std::vector<float> cores[3],
                          uint32_t r0, uint32_t r1, uint8_t bits,
                          const float * data, double & rel_frob, double & max_abs) {
    std::vector<float> deq[3];
    const std::vector<float> * use[3] = {&cores[0], &cores[1], &cores[2]};
    if (bits != 0) {
        for (uint32_t c = 0; c < L.core_count; ++c) {
            float scale = 0.0f;
            std::vector<int32_t> codes;
            quantize_core(cores[c], bits, scale, codes);
            dequantize_core(codes, scale, deq[c]);
            use[c] = &deq[c];
        }
    }
    std::vector<float> rec;
    if (L.matrix) {
        reconstruct_matrix_impl(use[0]->data(), use[1]->data(), L.rows, L.cols, r0, rec);
    } else {
        reconstruct_tensor_impl(use[0]->data(), use[1]->data(), use[2]->data(),
                                L.d0, L.d1, L.d2, r0, r1, rec);
    }
    if (rec.size() != L.elements) return false;
    for (float x : rec) {
        if (!std::isfinite(x)) return false;
    }
    measure_error(data, rec, L.elements, rel_frob, max_abs);
    return std::isfinite(rel_frob) && std::isfinite(max_abs);
}

// -----------------------------------------------------------------------------
// Receipt canonicalization
// -----------------------------------------------------------------------------

void append_sha(std::vector<uint8_t> & b, const uint8_t sha[32]) {
    b.insert(b.end(), sha, sha + 32);
}

void receipt_digest(const KvTensorCodecConfig & cfg,
                    uint8_t mode, uint32_t d0, uint32_t d1, uint32_t d2,
                    uint32_t rank0, uint32_t rank1, uint32_t core_count,
                    uint8_t core_bits, bool lossless, bool quantized,
                    uint64_t elements, uint64_t raw_bytes,
                    uint64_t payload_bytes, uint64_t wire_bytes,
                    double rel_error, double max_abs,
                    bool rel_ok, bool abs_ok, bool byte_ok,
                    const uint8_t input_sha[32], const uint8_t wire_sha[32],
                    uint8_t out[32]) {
    std::vector<uint8_t> buf;
    buf.reserve(320);
    static const char domain[] = "KVTT-RECEIPT-v1";
    append_bytes(buf, reinterpret_cast<const uint8_t *>(domain), sizeof(domain) - 1);
    buf.push_back(static_cast<uint8_t>(cfg.reshape));
    append_u32(buf, cfg.max_rank);
    append_u32(buf, cfg.min_rank);
    append_double(buf, cfg.max_rel_error);
    append_double(buf, cfg.max_abs_error);
    append_u64(buf, cfg.max_bytes);
    append_u32(buf, static_cast<uint32_t>(cfg.core_bit_ladder.size()));
    for (uint8_t b : cfg.core_bit_ladder) buf.push_back(b);
    buf.push_back(cfg.lossless_fallback ? 1u : 0u);
    append_u32(buf, cfg.jacobi_sweeps);
    append_double(buf, cfg.jacobi_tol);
    buf.push_back(mode);
    append_u32(buf, d0);
    append_u32(buf, d1);
    append_u32(buf, d2);
    append_u32(buf, rank0);
    append_u32(buf, rank1);
    append_u32(buf, core_count);
    buf.push_back(core_bits);
    buf.push_back(lossless ? 1u : 0u);
    buf.push_back(quantized ? 1u : 0u);
    append_u64(buf, elements);
    append_u64(buf, raw_bytes);
    append_u64(buf, payload_bytes);
    append_u64(buf, wire_bytes);
    append_double(buf, rel_error);
    append_double(buf, max_abs);
    buf.push_back(rel_ok ? 1u : 0u);
    buf.push_back(abs_ok ? 1u : 0u);
    buf.push_back(byte_ok ? 1u : 0u);
    append_sha(buf, input_sha);
    append_sha(buf, wire_sha);
    kv_tensor_sha256(buf.data(), buf.size(), out);
}

} // namespace

// -----------------------------------------------------------------------------
// Public status / config / hash
// -----------------------------------------------------------------------------

const char * kv_tensor_status_reason(KvTensorStatus status) noexcept {
    switch (status) {
        case KvTensorStatus::Ok: return "OK";
        case KvTensorStatus::InvalidArgument: return "NODATA:invalid-argument";
        case KvTensorStatus::InvalidConfig: return "NODATA:invalid-config";
        case KvTensorStatus::EmptyInput: return "NODATA:empty-input";
        case KvTensorStatus::ShapeMismatch: return "NODATA:shape-mismatch";
        case KvTensorStatus::ShapeOverflow: return "RED:shape-overflow";
        case KvTensorStatus::NonFiniteInput: return "NODATA:nonfinite-input";
        case KvTensorStatus::RankInfeasible: return "RED:rank-infeasible";
        case KvTensorStatus::UnsupportedQuantBits: return "NODATA:unsupported-quant-bits";
        case KvTensorStatus::DecompositionFailed: return "RED:decomposition-failed";
        case KvTensorStatus::ErrorBudgetUnsatisfiable: return "RED:error-budget-unsatisfiable";
        case KvTensorStatus::ByteBudgetUnsatisfiable: return "RED:byte-budget-unsatisfiable";
        case KvTensorStatus::LosslessTooLarge: return "RED:lossless-too-large";
        case KvTensorStatus::TruncatedWire: return "NODATA:truncated-wire";
        case KvTensorStatus::TrailingBytes: return "RED:trailing-bytes";
        case KvTensorStatus::BadMagic: return "RED:bad-magic";
        case KvTensorStatus::UnsupportedVersion: return "NODATA:unsupported-version";
        case KvTensorStatus::UnsupportedCodec: return "RED:unsupported-codec";
        case KvTensorStatus::UnsupportedMode: return "RED:unsupported-mode";
        case KvTensorStatus::MalformedHeader: return "RED:malformed-header";
        case KvTensorStatus::ChecksumMismatch: return "RED:checksum-mismatch";
        case KvTensorStatus::ShaMismatch: return "RED:sha-mismatch";
        case KvTensorStatus::PayloadSizeMismatch: return "RED:payload-size-mismatch";
        case KvTensorStatus::MalformedPayload: return "RED:malformed-payload";
        case KvTensorStatus::DecodeOverflow: return "RED:decode-overflow";
        case KvTensorStatus::DecodeNonFinite: return "RED:decode-nonfinite";
        case KvTensorStatus::RankGuard: return "RED:rank-guard";
    }
    return "RED:unknown-status";
}

const char * kv_tensor_status_reason(int32_t rc) noexcept {
    return kv_tensor_status_reason(static_cast<KvTensorStatus>(rc));
}

const char * kv_tensor_execution_class() noexcept {
    return "classical-cpu-deterministic";
}

const char * kv_tensor_claim_notice() noexcept {
    return "SYNTHETIC prototype: classical CPU TT-SVD codec, no quantum claim";
}

bool kv_tensor_config_valid(const KvTensorCodecConfig & cfg) noexcept {
    if (static_cast<uint8_t>(cfg.reshape) > 2) return false;
    if (cfg.max_rank < 1 || cfg.max_rank > kKvTensorMaxRank) return false;
    if (cfg.min_rank < 1 || cfg.min_rank > cfg.max_rank) return false;
    if (!std::isfinite(cfg.max_rel_error)) return false;
    if (cfg.max_rel_error < 0.0 || cfg.max_rel_error > 1.0) return false;
    if (!std::isfinite(cfg.max_abs_error)) return false;
    if (!(cfg.max_abs_error == -1.0 || cfg.max_abs_error >= 0.0)) return false;
    if (cfg.core_bit_ladder.empty()) return false;
    if (cfg.core_bit_ladder.size() > 8) return false;
    for (uint8_t b : cfg.core_bit_ladder) {
        if (b != 0 && b != 8 && b != 16) return false;
    }
    if (cfg.jacobi_sweeps < 1 || cfg.jacobi_sweeps > 256) return false;
    if (!std::isfinite(cfg.jacobi_tol)) return false;
    if (!(cfg.jacobi_tol > 0.0 && cfg.jacobi_tol <= 1e-3)) return false;
    return true;
}

const char * kv_tensor_config_reason(const KvTensorCodecConfig & cfg) noexcept {
    return kv_tensor_config_valid(cfg) ? "OK" : "NODATA:invalid-config";
}

uint64_t kv_tensor_fnv1a64(const uint8_t * data, size_t len) noexcept {
    uint64_t h = 14695981039346656037ull;
    if (data != nullptr) fnv_update(h, data, len);
    return h;
}

void kv_tensor_sha256(const uint8_t * data, size_t len, uint8_t out[32]) {
    Sha256Ctx ctx;
    ctx.init();
    if (data != nullptr && len != 0) ctx.update(data, len);
    ctx.final(out);
}

std::string kv_tensor_digest_hex(const uint8_t digest[32]) {
    static const char * hex = "0123456789abcdef";
    std::string s;
    s.reserve(64);
    for (int i = 0; i < 32; ++i) {
        s.push_back(hex[(digest[i] >> 4) & 0x0Fu]);
        s.push_back(hex[digest[i] & 0x0Fu]);
    }
    return s;
}

// -----------------------------------------------------------------------------
// Encode
// -----------------------------------------------------------------------------

KvTensorStatus kv_tensor_encode(
        const float * data,
        const KvTensorShape & shape,
        const KvTensorCodecConfig & cfg,
        std::vector<uint8_t> & out_wire,
        KvTensorEncodeStats * out_stats) {
    if (out_stats != nullptr) *out_stats = KvTensorEncodeStats{};
    out_wire.clear();
    if (data == nullptr) return KvTensorStatus::InvalidArgument;
    if (!kv_tensor_config_valid(cfg)) return KvTensorStatus::InvalidConfig;

    Layout L;
    KvTensorStatus st = resolve_layout(shape, cfg.reshape, L);
    if (st != KvTensorStatus::Ok) return st;
    if (L.elements == 0) return KvTensorStatus::EmptyInput;
    for (uint64_t i = 0; i < L.elements; ++i) {
        if (!std::isfinite(data[i])) return KvTensorStatus::NonFiniteInput;
    }

    // Canonical little-endian input bytes for the input hash.
    std::vector<uint8_t> input_le;
    input_le.reserve(static_cast<size_t>(L.elements) * 4);
    for (uint64_t i = 0; i < L.elements; ++i) append_f32(input_le, data[i]);

    // Rank feasibility under hard guards.
    if (L.matrix) {
        const uint64_t kmax = std::min<uint64_t>(L.rows, L.cols);
        if (cfg.min_rank > kmax || cfg.min_rank > cfg.max_rank) {
            return KvTensorStatus::RankInfeasible;
        }
    } else {
        const uint64_t k0max = std::min<uint64_t>(
            cfg.max_rank, std::min<uint64_t>(L.d0, static_cast<uint64_t>(L.d1) * L.d2));
        const uint64_t k1struct = std::min<uint64_t>(
            static_cast<uint64_t>(cfg.max_rank), L.d2);
        if (cfg.min_rank > k0max || cfg.min_rank > k1struct ||
            cfg.min_rank > static_cast<uint64_t>(L.d0) ||
            cfg.min_rank > static_cast<uint64_t>(L.d1) * L.d2) {
            return KvTensorStatus::RankInfeasible;
        }
    }

    struct Candidate {
        bool valid = false;
        uint8_t bits = 0;
        uint32_t r0 = 0, r1 = 0;
        std::vector<float> cores[3];
        uint64_t payload_bytes = 0;
        uint64_t wire_bytes = 0;
        double rel_error = 0.0;
        double max_abs_error = 0.0;
    };
    Candidate best;
    bool error_only = false;

    auto better = [](const Candidate & c, const Candidate & b) {
        if (!b.valid) return true;
        if (c.wire_bytes != b.wire_bytes) return c.wire_bytes < b.wire_bytes;
        if (c.rel_error != b.rel_error) return c.rel_error < b.rel_error;
        if (c.max_abs_error != b.max_abs_error) return c.max_abs_error < b.max_abs_error;
        if (c.bits != b.bits) return c.bits < b.bits;
        if (c.r0 != b.r0) return c.r0 < b.r0;
        return c.r1 < b.r1;
    };
    auto consider = [&](Candidate && c) {
        if (better(c, best)) best = std::move(c);
    };

    auto fill_candidate = [&](Candidate & c, uint8_t bits, uint32_t r0, uint32_t r1,
                              const std::vector<float> cores[3],
                              uint64_t payload, uint64_t wire,
                              double rel, double maxabs) {
        c = Candidate{};
        c.valid = true;
        c.bits = bits;
        c.r0 = r0;
        c.r1 = r1;
        for (uint32_t i = 0; i < L.core_count; ++i) c.cores[i] = cores[i];
        c.payload_bytes = payload;
        c.wire_bytes = wire;
        c.rel_error = rel;
        c.max_abs_error = maxabs;
    };

    if (L.matrix) {
        std::vector<double> a(static_cast<size_t>(L.rows) * L.cols);
        for (uint32_t i = 0; i < L.rows; ++i) {
            for (uint32_t j = 0; j < L.cols; ++j) {
                a[static_cast<size_t>(i) * L.cols + j] =
                    static_cast<double>(data[static_cast<size_t>(i) * L.cols + j]);
            }
        }
        SvdResult sv;
        if (!jacobi_svd(a, L.rows, L.cols, cfg.jacobi_sweeps, cfg.jacobi_tol, sv)) {
            return KvTensorStatus::DecompositionFailed;
        }
        double energy = 0.0;
        for (double s : sv.s) energy += s * s;
        const uint32_t rmax = static_cast<uint32_t>(
            std::min<uint64_t>(cfg.max_rank, std::min<uint64_t>(L.rows, L.cols)));

        for (uint8_t bits : cfg.core_bit_ladder) {
            double kept = 0.0;
            for (uint32_t r = cfg.min_rank; r <= rmax; ++r) {
                kept += sv.s[r - 1] * sv.s[r - 1];
                double disc = energy - kept;
                if (disc < 0.0) disc = 0.0;
                const double est_rel =
                    (energy > 0.0) ? std::sqrt(disc / energy) : 0.0;
                uint64_t payload = 0, wire = 0;
                if (!compute_wire_sizes(L, r, 0, bits, payload, wire)) continue;
                const bool over_bytes = (cfg.max_bytes != 0 && wire > cfg.max_bytes);
                if (est_rel > cfg.max_rel_error + 1e-9) continue;

                std::vector<float> cores[3];
                build_matrix_cores(sv, L.rows, L.cols, r, cores[0], cores[1]);
                double rel = 0.0, maxabs = 0.0;
                if (!evaluate_cores_error(L, cores, r, 0, bits, data, rel, maxabs)) {
                    continue;
                }
                const bool rel_ok = rel <= cfg.max_rel_error;
                const bool abs_ok =
                    (cfg.max_abs_error < 0.0) || (maxabs <= cfg.max_abs_error);
                if (!rel_ok || !abs_ok) continue;
                error_only = true;
                if (!over_bytes) {
                    Candidate c;
                    fill_candidate(c, bits, r, 0, cores, payload, wire, rel, maxabs);
                    consider(std::move(c));
                }
                break; // smallest feasible rank for this bit width
            }
        }
    } else {
        const uint32_t d0 = L.d0, d1 = L.d1, d2 = L.d2;
        const uint64_t cols0 = static_cast<uint64_t>(d1) * d2;
        std::vector<double> a0(static_cast<size_t>(d0) * cols0);
        for (uint32_t i = 0; i < d0; ++i) {
            for (uint64_t j = 0; j < cols0; ++j) {
                a0[static_cast<size_t>(i) * cols0 + j] =
                    static_cast<double>(data[static_cast<size_t>(i) * cols0 + j]);
            }
        }
        SvdResult sv0;
        if (!jacobi_svd(a0, d0, static_cast<uint32_t>(cols0),
                        cfg.jacobi_sweeps, cfg.jacobi_tol, sv0)) {
            return KvTensorStatus::DecompositionFailed;
        }
        double energy = 0.0;
        for (double s : sv0.s) energy += s * s;
        const uint32_t r0max = static_cast<uint32_t>(
            std::min<uint64_t>(cfg.max_rank, std::min<uint64_t>(d0, cols0)));

        for (uint32_t r0 = cfg.min_rank; r0 <= r0max; ++r0) {
            const uint32_t rows1 = r0 * d1;
            std::vector<double> c(static_cast<size_t>(rows1) * d2);
            for (uint32_t a = 0; a < r0; ++a) {
                for (uint32_t j = 0; j < d1; ++j) {
                    for (uint32_t k = 0; k < d2; ++k) {
                        c[(static_cast<size_t>(a) * d1 + j) * d2 + k] =
                            sv0.s[a] *
                            sv0.v[static_cast<size_t>(a) * cols0 +
                                  static_cast<size_t>(j) * d2 + k];
                    }
                }
            }
            SvdResult sv1;
            if (!jacobi_svd(c, rows1, d2, cfg.jacobi_sweeps, cfg.jacobi_tol, sv1)) {
                return KvTensorStatus::DecompositionFailed;
            }
            double kept0 = 0.0;
            for (uint32_t a = 0; a < r0; ++a) kept0 += sv0.s[a] * sv0.s[a];
            double total_c = 0.0;
            for (double s : sv1.s) total_c += s * s;
            double disc0 = energy - kept0;
            if (disc0 < 0.0) disc0 = 0.0;
            const uint32_t r1max = static_cast<uint32_t>(
                std::min<uint64_t>(cfg.max_rank,
                                   std::min<uint64_t>(static_cast<uint64_t>(rows1), d2)));

            for (uint8_t bits : cfg.core_bit_ladder) {
                double kept1 = 0.0;
                for (uint32_t r1 = cfg.min_rank; r1 <= r1max; ++r1) {
                    kept1 += sv1.s[r1 - 1] * sv1.s[r1 - 1];
                    double disc1 = total_c - kept1;
                    if (disc1 < 0.0) disc1 = 0.0;
                    double est_sq = disc0 + disc1;
                    if (est_sq < 0.0) est_sq = 0.0;
                    const double est_rel =
                        (energy > 0.0) ? std::sqrt(est_sq / energy) : 0.0;
                    uint64_t payload = 0, wire = 0;
                    if (!compute_wire_sizes(L, r0, r1, bits, payload, wire)) continue;
                    const bool over_bytes = (cfg.max_bytes != 0 && wire > cfg.max_bytes);
                    if (est_rel > cfg.max_rel_error + 1e-9) continue;

                    std::vector<float> cores[3];
                    build_tensor_cores(sv0, d0, d1, d2, r0, sv1, r1,
                                       cores[0], cores[1], cores[2]);
                    double rel = 0.0, maxabs = 0.0;
                    if (!evaluate_cores_error(L, cores, r0, r1, bits, data, rel, maxabs)) {
                        continue;
                    }
                    const bool rel_ok = rel <= cfg.max_rel_error;
                    const bool abs_ok =
                        (cfg.max_abs_error < 0.0) || (maxabs <= cfg.max_abs_error);
                    if (!rel_ok || !abs_ok) continue;
                    error_only = true;
                    if (!over_bytes) {
                        Candidate cand;
                        fill_candidate(cand, bits, r0, r1, cores, payload, wire,
                                       rel, maxabs);
                        consider(std::move(cand));
                    }
                    break; // smallest feasible r1 for this (r0, bits)
                }
            }
        }
    }

    // Raw lossless fallback path.
    if (!best.valid) {
        if (!cfg.lossless_fallback) {
            return error_only ? KvTensorStatus::ByteBudgetUnsatisfiable
                              : KvTensorStatus::ErrorBudgetUnsatisfiable;
        }
        const uint64_t raw_payload = L.elements * 4ull;
        if (raw_payload > kKvTensorMaxPayloadBytes) {
            return KvTensorStatus::LosslessTooLarge;
        }
        const uint64_t wire_bytes = kKvTensorHeaderBytes + raw_payload;
        if (cfg.max_bytes != 0 && wire_bytes > cfg.max_bytes) {
            return KvTensorStatus::ByteBudgetUnsatisfiable;
        }
        std::vector<uint8_t> payload;
        payload.reserve(static_cast<size_t>(raw_payload));
        for (uint64_t i = 0; i < L.elements; ++i) append_f32(payload, data[i]);
        if (payload.size() != raw_payload) return KvTensorStatus::LosslessTooLarge;

        uint8_t hdr[kKvTensorHeaderBytes];
        std::memset(hdr, 0, sizeof(hdr));
        std::memcpy(hdr, kKvTensorMagic, 4);
        wr_u16(hdr + 4, kKvTensorVersion);
        hdr[6] = kKvTensorCodecRaw;
        hdr[7] = L.mode;
        hdr[8] = kKvTensorFlagLossless;
        hdr[9] = 0;
        wr_u32(hdr + 12, L.d0);
        wr_u32(hdr + 16, L.d1);
        wr_u32(hdr + 20, L.d2);
        wr_u32(hdr + 24, 0);
        wr_u32(hdr + 28, 0);
        wr_u64(hdr + 32, L.elements);
        wr_u32(hdr + 40, 0);
        wr_u64(hdr + 48, raw_payload);
        wr_u64(hdr + 56, raw_payload);
        uint64_t chk = 14695981039346656037ull;
        fnv_update(chk, hdr, 64);
        fnv_update(chk, payload.data(), payload.size());
        wr_u64(hdr + 64, chk);
        sha256_parts(hdr, 80, payload.data(), payload.size(), hdr + 80);

        out_wire.assign(hdr, hdr + kKvTensorHeaderBytes);
        out_wire.insert(out_wire.end(), payload.begin(), payload.end());

        if (out_stats != nullptr) {
            KvTensorEncodeStats st_out;
            st_out.mode = L.mode;
            st_out.d0 = L.d0;
            st_out.d1 = L.d1;
            st_out.d2 = L.d2;
            st_out.rank0 = 0;
            st_out.rank1 = 0;
            st_out.core_count = 0;
            st_out.core_bits = 0;
            st_out.lossless = true;
            st_out.quantized = false;
            st_out.elements = L.elements;
            st_out.raw_bytes = raw_payload;
            st_out.payload_bytes = raw_payload;
            st_out.wire_bytes = wire_bytes;
            st_out.rel_frobenius_error = 0.0;
            st_out.max_abs_error = 0.0;
            st_out.compression_ratio =
                static_cast<double>(raw_payload) / static_cast<double>(wire_bytes);
            st_out.error_budget_ok = true; // exact
            st_out.abs_budget_ok = true;
            st_out.byte_budget_ok = (cfg.max_bytes == 0 || wire_bytes <= cfg.max_bytes);
            kv_tensor_sha256(input_le.data(), input_le.size(), st_out.input_sha256);
            kv_tensor_sha256(out_wire.data(), out_wire.size(), st_out.wire_sha256);
            receipt_digest(cfg, st_out.mode, st_out.d0, st_out.d1, st_out.d2,
                           st_out.rank0, st_out.rank1, st_out.core_count,
                           st_out.core_bits, st_out.lossless, st_out.quantized,
                           st_out.elements, st_out.raw_bytes, st_out.payload_bytes,
                           st_out.wire_bytes, st_out.rel_frobenius_error,
                           st_out.max_abs_error, st_out.error_budget_ok,
                           st_out.abs_budget_ok, st_out.byte_budget_ok,
                           st_out.input_sha256, st_out.wire_sha256,
                           st_out.receipt_sha256);
            st_out.input_sha256_hex = kv_tensor_digest_hex(st_out.input_sha256);
            st_out.wire_sha256_hex = kv_tensor_digest_hex(st_out.wire_sha256);
            st_out.receipt_sha256_hex = kv_tensor_digest_hex(st_out.receipt_sha256);
            *out_stats = std::move(st_out);
        }
        return KvTensorStatus::Ok;
    }

    // Serialize best compressed candidate.
    const uint8_t bits = best.bits;
    std::vector<uint8_t> payload;
    payload.reserve(static_cast<size_t>(best.payload_bytes));
    for (uint32_t c = 0; c < L.core_count; ++c) {
        if (bits == 0) {
            for (float x : best.cores[c]) append_f32(payload, x);
        } else {
            float scale = 0.0f;
            std::vector<int32_t> codes;
            quantize_core(best.cores[c], bits, scale, codes);
            append_f32(payload, scale);
            if (bits == 8) {
                for (int32_t code : codes) {
                    payload.push_back(static_cast<uint8_t>(static_cast<int8_t>(code)));
                }
            } else {
                for (int32_t code : codes) {
                    const uint16_t u = static_cast<uint16_t>(static_cast<int16_t>(code));
                    payload.push_back(static_cast<uint8_t>(u & 0xFFu));
                    payload.push_back(static_cast<uint8_t>((u >> 8) & 0xFFu));
                }
            }
        }
    }
    if (payload.size() != best.payload_bytes) {
        return KvTensorStatus::DecompositionFailed;
    }

    uint8_t hdr[kKvTensorHeaderBytes];
    std::memset(hdr, 0, sizeof(hdr));
    std::memcpy(hdr, kKvTensorMagic, 4);
    wr_u16(hdr + 4, kKvTensorVersion);
    hdr[6] = kKvTensorCodecTt;
    hdr[7] = L.mode;
    uint8_t flags = 0;
    if (bits != 0) flags |= kKvTensorFlagQuantized;
    hdr[8] = flags;
    hdr[9] = bits;
    wr_u32(hdr + 12, L.d0);
    wr_u32(hdr + 16, L.d1);
    wr_u32(hdr + 20, L.d2);
    wr_u32(hdr + 24, best.r0);
    wr_u32(hdr + 28, best.r1);
    wr_u64(hdr + 32, L.elements);
    wr_u32(hdr + 40, L.core_count);
    wr_u64(hdr + 48, best.payload_bytes);
    wr_u64(hdr + 56, L.elements * 4ull);
    uint64_t chk = 14695981039346656037ull;
    fnv_update(chk, hdr, 64);
    fnv_update(chk, payload.data(), payload.size());
    wr_u64(hdr + 64, chk);
    sha256_parts(hdr, 80, payload.data(), payload.size(), hdr + 80);

    out_wire.assign(hdr, hdr + kKvTensorHeaderBytes);
    out_wire.insert(out_wire.end(), payload.begin(), payload.end());

    if (out_stats != nullptr) {
        KvTensorEncodeStats st_out;
        st_out.mode = L.mode;
        st_out.d0 = L.d0;
        st_out.d1 = L.d1;
        st_out.d2 = L.d2;
        st_out.rank0 = best.r0;
        st_out.rank1 = best.r1;
        st_out.core_count = L.core_count;
        st_out.core_bits = bits;
        st_out.lossless = false;
        st_out.quantized = (bits != 0);
        st_out.elements = L.elements;
        st_out.raw_bytes = L.elements * 4ull;
        st_out.payload_bytes = best.payload_bytes;
        st_out.wire_bytes = best.wire_bytes;
        st_out.rel_frobenius_error = best.rel_error;
        st_out.max_abs_error = best.max_abs_error;
        st_out.compression_ratio =
            static_cast<double>(st_out.raw_bytes) / static_cast<double>(st_out.wire_bytes);
        st_out.error_budget_ok = best.rel_error <= cfg.max_rel_error;
        st_out.abs_budget_ok =
            (cfg.max_abs_error < 0.0) || (best.max_abs_error <= cfg.max_abs_error);
        st_out.byte_budget_ok =
            (cfg.max_bytes == 0 || best.wire_bytes <= cfg.max_bytes);
        kv_tensor_sha256(input_le.data(), input_le.size(), st_out.input_sha256);
        kv_tensor_sha256(out_wire.data(), out_wire.size(), st_out.wire_sha256);
        receipt_digest(cfg, st_out.mode, st_out.d0, st_out.d1, st_out.d2,
                       st_out.rank0, st_out.rank1, st_out.core_count,
                       st_out.core_bits, st_out.lossless, st_out.quantized,
                       st_out.elements, st_out.raw_bytes, st_out.payload_bytes,
                       st_out.wire_bytes, st_out.rel_frobenius_error,
                       st_out.max_abs_error, st_out.error_budget_ok,
                       st_out.abs_budget_ok, st_out.byte_budget_ok,
                       st_out.input_sha256, st_out.wire_sha256,
                       st_out.receipt_sha256);
        st_out.input_sha256_hex = kv_tensor_digest_hex(st_out.input_sha256);
        st_out.wire_sha256_hex = kv_tensor_digest_hex(st_out.wire_sha256);
        st_out.receipt_sha256_hex = kv_tensor_digest_hex(st_out.receipt_sha256);
        *out_stats = std::move(st_out);
    }
    return KvTensorStatus::Ok;
}

// -----------------------------------------------------------------------------
// Decode
// -----------------------------------------------------------------------------

KvTensorStatus kv_tensor_decode(
        const uint8_t * wire,
        size_t wire_len,
        std::vector<float> & out,
        KvTensorDecodeStats * out_stats) {
    if (out_stats != nullptr) *out_stats = KvTensorDecodeStats{};
    out.clear();
    if (wire == nullptr) return KvTensorStatus::InvalidArgument;
    if (wire_len < kKvTensorHeaderBytes) return KvTensorStatus::TruncatedWire;
    if (std::memcmp(wire, kKvTensorMagic, 4) != 0) return KvTensorStatus::BadMagic;

    const uint16_t version = rd_u16(wire + 4);
    if (version != kKvTensorVersion) return KvTensorStatus::UnsupportedVersion;
    const uint8_t codec = wire[6];
    if (codec != kKvTensorCodecTt && codec != kKvTensorCodecRaw) {
        return KvTensorStatus::UnsupportedCodec;
    }
    const uint8_t mode = wire[7];
    if (mode > kKvTensorModeReshapedMatrix) return KvTensorStatus::UnsupportedMode;
    const uint8_t flags = wire[8];
    const uint8_t core_bits = wire[9];

    const uint32_t d0 = rd_u32(wire + 12);
    const uint32_t d1 = rd_u32(wire + 16);
    const uint32_t d2 = rd_u32(wire + 20);
    const uint32_t rank0 = rd_u32(wire + 24);
    const uint32_t rank1 = rd_u32(wire + 28);
    const uint64_t elements = rd_u64(wire + 32);
    const uint32_t core_count = rd_u32(wire + 40);
    const uint64_t payload_bytes = rd_u64(wire + 48);
    const uint64_t uncompressed_bytes = rd_u64(wire + 56);
    const uint64_t stored_checksum = rd_u64(wire + 64);
    const uint64_t stored_sha_lo = rd_u64(wire + 80);
    const uint64_t stored_sha_hi = rd_u64(wire + 88);

    if (payload_bytes > kKvTensorMaxPayloadBytes) {
        return KvTensorStatus::PayloadSizeMismatch;
    }
    const size_t avail = wire_len - kKvTensorHeaderBytes;
    if (payload_bytes > static_cast<uint64_t>(avail)) {
        return KvTensorStatus::TruncatedWire;
    }
    if (payload_bytes < static_cast<uint64_t>(avail)) {
        return KvTensorStatus::TrailingBytes;
    }
    const uint8_t * payload = wire + kKvTensorHeaderBytes;

    uint64_t chk = 14695981039346656037ull;
    fnv_update(chk, wire, 64);
    fnv_update(chk, payload, static_cast<size_t>(payload_bytes));
    if (chk != stored_checksum) return KvTensorStatus::ChecksumMismatch;

    uint8_t sha[32];
    sha256_parts(wire, 80, payload, static_cast<size_t>(payload_bytes), sha);
    if (std::memcmp(sha, wire + 80, 32) != 0) return KvTensorStatus::ShaMismatch;
    (void)stored_sha_lo;
    (void)stored_sha_hi;

    if ((flags & static_cast<uint8_t>(~kKvTensorKnownFlags)) != 0) {
        return KvTensorStatus::MalformedHeader;
    }
    if (core_bits != 0 && core_bits != 8 && core_bits != 16) {
        return KvTensorStatus::UnsupportedQuantBits;
    }

    // Reserved bytes must be zero.
    for (size_t i = 10; i < 12; ++i) if (wire[i] != 0) return KvTensorStatus::MalformedHeader;
    for (size_t i = 44; i < 48; ++i) if (wire[i] != 0) return KvTensorStatus::MalformedHeader;
    for (size_t i = 72; i < 80; ++i) if (wire[i] != 0) return KvTensorStatus::MalformedHeader;
    for (size_t i = 112; i < 128; ++i) if (wire[i] != 0) return KvTensorStatus::MalformedHeader;

    // Logical shape validation.
    Layout L;
    L.mode = mode;
    L.d0 = d0; L.d1 = d1; L.d2 = d2;
    L.matrix = (mode != kKvTensorModeTensor3D);
    if (mode == kKvTensorModeTensor3D) {
        if (d0 == 0 || d1 == 0 || d2 == 0) return KvTensorStatus::MalformedHeader;
        if (d0 > kKvTensorMaxDim || d1 > kKvTensorMaxDim || d2 > kKvTensorMaxDim) {
            return KvTensorStatus::DecodeOverflow;
        }
        const uint64_t prod = static_cast<uint64_t>(d0) * d1 * d2;
        if (prod > kKvTensorMaxElements) return KvTensorStatus::DecodeOverflow;
        if (prod != elements) return KvTensorStatus::MalformedHeader;
        L.elements = elements;
        L.core_count = 3;
    } else if (mode == kKvTensorModeMatrix2D) {
        if (d0 == 0 || d1 == 0) return KvTensorStatus::MalformedHeader;
        if (d2 != 1) return KvTensorStatus::MalformedHeader;
        if (d0 > kKvTensorMaxDim || d1 > kKvTensorMaxDim) {
            return KvTensorStatus::DecodeOverflow;
        }
        const uint64_t prod = static_cast<uint64_t>(d0) * d1;
        if (prod > kKvTensorMaxElements) return KvTensorStatus::DecodeOverflow;
        if (prod != elements) return KvTensorStatus::MalformedHeader;
        L.rows = d0;
        L.cols = d1;
        L.elements = elements;
        L.core_count = 2;
    } else { // reshaped matrix
        if (d0 == 0 || d1 == 0 || d2 == 0) return KvTensorStatus::MalformedHeader;
        if (d0 > kKvTensorMaxDim || d1 > kKvTensorMaxDim || d2 > kKvTensorMaxDim) {
            return KvTensorStatus::DecodeOverflow;
        }
        const uint64_t d0d1 = static_cast<uint64_t>(d0) * d1;
        if (d0d1 > std::numeric_limits<uint32_t>::max()) {
            return KvTensorStatus::DecodeOverflow;
        }
        const uint64_t prod = d0d1 * d2;
        if (prod > kKvTensorMaxElements) return KvTensorStatus::DecodeOverflow;
        if (prod != elements) return KvTensorStatus::MalformedHeader;
        L.rows = static_cast<uint32_t>(d0d1);
        L.cols = d2;
        L.elements = elements;
        L.core_count = 2;
    }
    if (uncompressed_bytes != elements * 4ull) return KvTensorStatus::MalformedHeader;

    const bool lossless = (flags & kKvTensorFlagLossless) != 0;
    const bool quantized = (flags & kKvTensorFlagQuantized) != 0;

    if (codec == kKvTensorCodecRaw) {
        if (core_bits != 0 || quantized || core_count != 0 || rank0 != 0 || rank1 != 0) {
            return KvTensorStatus::MalformedHeader;
        }
        if (payload_bytes != elements * 4ull) return KvTensorStatus::PayloadSizeMismatch;
        out.resize(static_cast<size_t>(elements));
        for (uint64_t i = 0; i < elements; ++i) {
            const float f = rd_f32(payload + static_cast<size_t>(i) * 4);
            if (!std::isfinite(f)) return KvTensorStatus::DecodeNonFinite;
            out[static_cast<size_t>(i)] = f;
        }
        if (out_stats != nullptr) {
            KvTensorDecodeStats s;
            s.mode = mode; s.d0 = d0; s.d1 = d1; s.d2 = d2;
            s.rank0 = 0; s.rank1 = 0; s.core_count = 0; s.core_bits = 0;
            s.lossless = true; s.quantized = false;
            s.elements = elements; s.payload_bytes = payload_bytes;
            s.wire_bytes = wire_len;
            std::memcpy(s.wire_sha256, sha, 32);
            *out_stats = s;
        }
        return KvTensorStatus::Ok;
    }

    // TT compressed stream checks.
    if (lossless) return KvTensorStatus::MalformedHeader;
    if (core_count != L.core_count) return KvTensorStatus::RankGuard;
    if (core_bits == 0 && quantized) return KvTensorStatus::MalformedHeader;
    if (core_bits != 0 && !quantized) return KvTensorStatus::MalformedHeader;

    uint64_t counts[3] = {0, 0, 0};
    if (L.matrix) {
        if (rank0 < 1 || rank0 > kKvTensorMaxRank || rank1 != 0) {
            return KvTensorStatus::RankGuard;
        }
        const uint64_t kmax = std::min<uint64_t>(L.rows, L.cols);
        if (rank0 > kmax) return KvTensorStatus::RankGuard;
        counts[0] = static_cast<uint64_t>(L.rows) * rank0;
        counts[1] = static_cast<uint64_t>(rank0) * L.cols;
    } else {
        if (rank0 < 1 || rank0 > kKvTensorMaxRank ||
            rank1 < 1 || rank1 > kKvTensorMaxRank) {
            return KvTensorStatus::RankGuard;
        }
        if (rank0 > d0 || rank0 > static_cast<uint64_t>(d1) * d2) {
            return KvTensorStatus::RankGuard;
        }
        if (rank1 > static_cast<uint64_t>(rank0) * d1 || rank1 > d2) {
            return KvTensorStatus::RankGuard;
        }
        counts[0] = static_cast<uint64_t>(d0) * rank0;
        counts[1] = static_cast<uint64_t>(rank0) * d1 * rank1;
        counts[2] = static_cast<uint64_t>(rank1) * d2;
    }
    uint64_t total = 0;
    for (uint32_t i = 0; i < L.core_count; ++i) total += counts[i];
    if (total > kKvTensorMaxCoreElems) return KvTensorStatus::DecodeOverflow;
    uint64_t expected_payload = 0;
    if (core_bits == 0) {
        expected_payload = total * 4ull;
    } else {
        const uint64_t code_bytes = (core_bits == 8) ? 1ull : 2ull;
        expected_payload = static_cast<uint64_t>(L.core_count) * 4ull +
                           total * code_bytes;
    }
    if (payload_bytes != expected_payload) return KvTensorStatus::PayloadSizeMismatch;

    std::vector<float> cores[3];
    size_t off = 0;
    for (uint32_t c = 0; c < L.core_count; ++c) {
        const size_t n = static_cast<size_t>(counts[c]);
        cores[c].resize(n);
        if (core_bits == 0) {
            for (size_t i = 0; i < n; ++i) {
                if (off + 4 > payload_bytes) return KvTensorStatus::MalformedPayload;
                const float f = rd_f32(payload + off);
                off += 4;
                if (!std::isfinite(f)) return KvTensorStatus::DecodeNonFinite;
                cores[c][i] = f;
            }
        } else {
            if (off + 4 > payload_bytes) return KvTensorStatus::MalformedPayload;
            const float scale = rd_f32(payload + off);
            off += 4;
            if (!std::isfinite(scale)) return KvTensorStatus::DecodeNonFinite;
            if (scale < 0.0f) return KvTensorStatus::MalformedPayload;
            const size_t code_bytes = (core_bits == 8) ? 1u : 2u;
            for (size_t i = 0; i < n; ++i) {
                if (off + code_bytes > payload_bytes) {
                    return KvTensorStatus::MalformedPayload;
                }
                int32_t code = 0;
                if (core_bits == 8) {
                    code = static_cast<int8_t>(payload[off]);
                    off += 1;
                } else {
                    const uint16_t u = rd_u16(payload + off);
                    code = static_cast<int16_t>(u);
                    off += 2;
                }
                if (scale == 0.0f && code != 0) return KvTensorStatus::MalformedPayload;
                const float val = static_cast<float>(
                    static_cast<double>(scale) * static_cast<double>(code));
                if (!std::isfinite(val)) return KvTensorStatus::DecodeNonFinite;
                cores[c][i] = val;
            }
        }
    }
    if (off != payload_bytes) return KvTensorStatus::MalformedPayload;

    std::vector<float> rec;
    if (L.matrix) {
        reconstruct_matrix_impl(cores[0].data(), cores[1].data(),
                                L.rows, L.cols, rank0, rec);
    } else {
        reconstruct_tensor_impl(cores[0].data(), cores[1].data(), cores[2].data(),
                                d0, d1, d2, rank0, rank1, rec);
    }
    if (rec.size() != L.elements) return KvTensorStatus::MalformedPayload;
    for (float f : rec) {
        if (!std::isfinite(f)) return KvTensorStatus::DecodeNonFinite;
    }
    out = std::move(rec);
    if (out_stats != nullptr) {
        KvTensorDecodeStats s;
        s.mode = mode; s.d0 = d0; s.d1 = d1; s.d2 = d2;
        s.rank0 = rank0; s.rank1 = rank1;
        s.core_count = core_count; s.core_bits = core_bits;
        s.lossless = false; s.quantized = quantized;
        s.elements = elements; s.payload_bytes = payload_bytes;
        s.wire_bytes = wire_len;
        std::memcpy(s.wire_sha256, sha, 32);
        *out_stats = s;
    }
    return KvTensorStatus::Ok;
}

// -----------------------------------------------------------------------------
// Receipt verification
// -----------------------------------------------------------------------------

bool kv_tensor_verify_receipt(
        const KvTensorEncodeStats & stats,
        const float * input,
        size_t input_count,
        const uint8_t * wire,
        size_t wire_len,
        const KvTensorCodecConfig & cfg) {
    if (!kv_tensor_config_valid(cfg)) return false;
    if (stats.wire_bytes != wire_len) return false;
    if (stats.elements != input_count) return false;
    if (input == nullptr && input_count != 0) return false;
    if (wire == nullptr && wire_len != 0) return false;
    if (input_count > kKvTensorMaxElements) return false;

    std::vector<uint8_t> input_le;
    input_le.reserve(input_count * 4);
    for (size_t i = 0; i < input_count; ++i) append_f32(input_le, input[i]);
    uint8_t input_sha[32];
    uint8_t wire_sha[32];
    kv_tensor_sha256(input_le.data(), input_le.size(), input_sha);
    kv_tensor_sha256(wire, wire_len, wire_sha);
    if (std::memcmp(input_sha, stats.input_sha256, 32) != 0) return false;
    if (std::memcmp(wire_sha, stats.wire_sha256, 32) != 0) return false;

    uint8_t digest[32];
    receipt_digest(cfg, static_cast<uint8_t>(stats.mode), stats.d0, stats.d1, stats.d2,
                   stats.rank0, stats.rank1, stats.core_count, stats.core_bits,
                   stats.lossless, stats.quantized, stats.elements, stats.raw_bytes,
                   stats.payload_bytes, stats.wire_bytes,
                   stats.rel_frobenius_error, stats.max_abs_error,
                   stats.error_budget_ok, stats.abs_budget_ok, stats.byte_budget_ok,
                   input_sha, wire_sha, digest);
    if (std::memcmp(digest, stats.receipt_sha256, 32) != 0) return false;
    if (stats.receipt_sha256_hex != kv_tensor_digest_hex(stats.receipt_sha256)) {
        return false;
    }
    return true;
}

// -----------------------------------------------------------------------------
// Fixed-rank TT decompose / reconstruct
// -----------------------------------------------------------------------------

KvTensorStatus kv_tensor_decompose_fixed(
        const float * data,
        const KvTensorShape & shape,
        KvTensorReshape reshape,
        uint32_t rank0,
        uint32_t rank1,
        KvTensorTtCores & out) {
    out = KvTensorTtCores{};
    if (data == nullptr) return KvTensorStatus::InvalidArgument;
    Layout L;
    KvTensorStatus st = resolve_layout(shape, reshape, L);
    if (st != KvTensorStatus::Ok) return st;
    if (L.elements == 0) return KvTensorStatus::EmptyInput;
    for (uint64_t i = 0; i < L.elements; ++i) {
        if (!std::isfinite(data[i])) return KvTensorStatus::NonFiniteInput;
    }
    const uint32_t sweeps = 32;
    const double tol = 1e-12;

    if (L.matrix) {
        if (rank1 != 0) return KvTensorStatus::InvalidArgument;
        if (rank0 < 1 || rank0 > kKvTensorMaxRank ||
            rank0 > std::min(L.rows, L.cols)) {
            return KvTensorStatus::RankInfeasible;
        }
        uint64_t counts[3] = {0, 0, 0};
        uint32_t ncores = 0;
        if (!core_counts(L, rank0, 0, counts, ncores)) {
            return KvTensorStatus::RankInfeasible;
        }
        if (counts[0] + counts[1] > kKvTensorMaxCoreElems) {
            return KvTensorStatus::ShapeOverflow;
        }
        std::vector<double> a(static_cast<size_t>(L.rows) * L.cols);
        for (uint32_t i = 0; i < L.rows; ++i) {
            for (uint32_t j = 0; j < L.cols; ++j) {
                a[static_cast<size_t>(i) * L.cols + j] =
                    static_cast<double>(data[static_cast<size_t>(i) * L.cols + j]);
            }
        }
        SvdResult sv;
        if (!jacobi_svd(a, L.rows, L.cols, sweeps, tol, sv)) {
            return KvTensorStatus::DecompositionFailed;
        }
        build_matrix_cores(sv, L.rows, L.cols, rank0, out.core0, out.core1);
        std::vector<float> rec;
        reconstruct_matrix_impl(out.core0.data(), out.core1.data(),
                                L.rows, L.cols, rank0, rec);
        measure_error(data, rec, L.elements, out.rel_frobenius_error,
                      out.max_abs_error);
        out.mode = L.mode;
        out.d0 = L.d0; out.d1 = L.d1; out.d2 = L.d2;
        out.rank0 = rank0; out.rank1 = 0; out.core_count = 2;
        return KvTensorStatus::Ok;
    }

    if (rank0 < 1 || rank0 > kKvTensorMaxRank ||
        rank1 < 1 || rank1 > kKvTensorMaxRank) {
        return KvTensorStatus::RankInfeasible;
    }
    if (rank0 > L.d0 || rank0 > static_cast<uint64_t>(L.d1) * L.d2) {
        return KvTensorStatus::RankInfeasible;
    }
    if (rank1 > static_cast<uint64_t>(rank0) * L.d1 || rank1 > L.d2) {
        return KvTensorStatus::RankInfeasible;
    }
    uint64_t counts[3] = {0, 0, 0};
    uint32_t ncores = 0;
    if (!core_counts(L, rank0, rank1, counts, ncores)) {
        return KvTensorStatus::RankInfeasible;
    }
    if (counts[0] + counts[1] + counts[2] > kKvTensorMaxCoreElems) {
        return KvTensorStatus::ShapeOverflow;
    }
    const uint32_t d0 = L.d0, d1 = L.d1, d2 = L.d2;
    const uint64_t cols0 = static_cast<uint64_t>(d1) * d2;
    std::vector<double> a0(static_cast<size_t>(d0) * cols0);
    for (uint32_t i = 0; i < d0; ++i) {
        for (uint64_t j = 0; j < cols0; ++j) {
            a0[static_cast<size_t>(i) * cols0 + j] =
                static_cast<double>(data[static_cast<size_t>(i) * cols0 + j]);
        }
    }
    SvdResult sv0;
    if (!jacobi_svd(a0, d0, static_cast<uint32_t>(cols0), sweeps, tol, sv0)) {
        return KvTensorStatus::DecompositionFailed;
    }
    const uint32_t rows1 = rank0 * d1;
    std::vector<double> c(static_cast<size_t>(rows1) * d2);
    for (uint32_t a = 0; a < rank0; ++a) {
        for (uint32_t j = 0; j < d1; ++j) {
            for (uint32_t k = 0; k < d2; ++k) {
                c[(static_cast<size_t>(a) * d1 + j) * d2 + k] =
                    sv0.s[a] *
                    sv0.v[static_cast<size_t>(a) * cols0 +
                          static_cast<size_t>(j) * d2 + k];
            }
        }
    }
    SvdResult sv1;
    if (!jacobi_svd(c, rows1, d2, sweeps, tol, sv1)) {
        return KvTensorStatus::DecompositionFailed;
    }
    build_tensor_cores(sv0, d0, d1, d2, rank0, sv1, rank1,
                       out.core0, out.core1, out.core2);
    std::vector<float> rec;
    reconstruct_tensor_impl(out.core0.data(), out.core1.data(), out.core2.data(),
                            d0, d1, d2, rank0, rank1, rec);
    measure_error(data, rec, L.elements, out.rel_frobenius_error, out.max_abs_error);
    out.mode = L.mode;
    out.d0 = d0; out.d1 = d1; out.d2 = d2;
    out.rank0 = rank0; out.rank1 = rank1; out.core_count = 3;
    return KvTensorStatus::Ok;
}

KvTensorStatus kv_tensor_reconstruct(
        const KvTensorTtCores & cores,
        std::vector<float> & out) {
    out.clear();
    if (cores.mode > kKvTensorModeReshapedMatrix) {
        return KvTensorStatus::UnsupportedMode;
    }
    if (cores.d0 > kKvTensorMaxDim || cores.d1 > kKvTensorMaxDim ||
        cores.d2 > kKvTensorMaxDim) {
        return KvTensorStatus::DecodeOverflow;
    }
    Layout L;
    L.mode = cores.mode;
    L.d0 = cores.d0; L.d1 = cores.d1; L.d2 = cores.d2;
    L.matrix = (cores.mode != kKvTensorModeTensor3D);
    if (cores.mode == kKvTensorModeTensor3D) {
        if (cores.d0 == 0 || cores.d1 == 0 || cores.d2 == 0) {
            return KvTensorStatus::ShapeMismatch;
        }
        L.elements = static_cast<uint64_t>(cores.d0) * cores.d1 * cores.d2;
        L.core_count = 3;
    } else if (cores.mode == kKvTensorModeMatrix2D) {
        if (cores.d0 == 0 || cores.d1 == 0 || cores.d2 != 1) {
            return KvTensorStatus::ShapeMismatch;
        }
        L.rows = cores.d0; L.cols = cores.d1;
        L.elements = static_cast<uint64_t>(cores.d0) * cores.d1;
        L.core_count = 2;
    } else {
        if (cores.d0 == 0 || cores.d1 == 0 || cores.d2 == 0) {
            return KvTensorStatus::ShapeMismatch;
        }
        const uint64_t rows = static_cast<uint64_t>(cores.d0) * cores.d1;
        if (rows > std::numeric_limits<uint32_t>::max()) {
            return KvTensorStatus::DecodeOverflow;
        }
        L.rows = static_cast<uint32_t>(rows);
        L.cols = cores.d2;
        L.elements = rows * cores.d2;
        L.core_count = 2;
    }
    if (L.elements > kKvTensorMaxElements) return KvTensorStatus::DecodeOverflow;
    if (cores.core_count != L.core_count) return KvTensorStatus::RankGuard;

    uint64_t counts[3] = {0, 0, 0};
    uint32_t ncores = 0;
    if (!core_counts(L, cores.rank0, cores.rank1, counts, ncores)) {
        return KvTensorStatus::RankGuard;
    }
    if (L.matrix) {
        if (cores.rank0 < 1 || cores.rank0 > kKvTensorMaxRank ||
            cores.rank0 > std::min(L.rows, L.cols) || cores.rank1 != 0) {
            return KvTensorStatus::RankGuard;
        }
    } else {
        if (cores.rank0 < 1 || cores.rank0 > kKvTensorMaxRank ||
            cores.rank1 < 1 || cores.rank1 > kKvTensorMaxRank) {
            return KvTensorStatus::RankGuard;
        }
        if (cores.rank0 > cores.d0 ||
            cores.rank0 > static_cast<uint64_t>(cores.d1) * cores.d2 ||
            cores.rank1 > static_cast<uint64_t>(cores.rank0) * cores.d1 ||
            cores.rank1 > cores.d2) {
            return KvTensorStatus::RankGuard;
        }
    }
    if (cores.core0.size() != counts[0] || cores.core1.size() != counts[1] ||
        (L.matrix && !cores.core2.empty()) ||
        (!L.matrix && cores.core2.size() != counts[2])) {
        return KvTensorStatus::MalformedPayload;
    }
    for (float x : cores.core0) if (!std::isfinite(x)) return KvTensorStatus::DecodeNonFinite;
    for (float x : cores.core1) if (!std::isfinite(x)) return KvTensorStatus::DecodeNonFinite;
    for (float x : cores.core2) if (!std::isfinite(x)) return KvTensorStatus::DecodeNonFinite;

    if (L.matrix) {
        reconstruct_matrix_impl(cores.core0.data(), cores.core1.data(),
                                L.rows, L.cols, cores.rank0, out);
    } else {
        reconstruct_tensor_impl(cores.core0.data(), cores.core1.data(),
                                cores.core2.data(), cores.d0, cores.d1, cores.d2,
                                cores.rank0, cores.rank1, out);
    }
    for (float x : out) if (!std::isfinite(x)) return KvTensorStatus::DecodeNonFinite;
    return KvTensorStatus::Ok;
}

// -----------------------------------------------------------------------------
// Matched equal-byte baselines
// -----------------------------------------------------------------------------

KvTensorStatus kv_tensor_baseline_matrix(
        const float * data,
        const KvTensorShape & shape,
        uint64_t max_wire_bytes,
        KvTensorBaselineResult & out) {
    out = KvTensorBaselineResult{};
    if (data == nullptr) return KvTensorStatus::InvalidArgument;
    Layout L;
    KvTensorStatus st = resolve_layout(shape, KvTensorReshape::AsGiven, L);
    if (st != KvTensorStatus::Ok) return st;
    if (L.elements == 0) return KvTensorStatus::EmptyInput;
    for (uint64_t i = 0; i < L.elements; ++i) {
        if (!std::isfinite(data[i])) return KvTensorStatus::NonFiniteInput;
    }
    uint32_t rows = 0, cols = 0;
    if (L.mode == kKvTensorModeMatrix2D) {
        rows = L.rows;
        cols = L.cols;
    } else {
        const uint64_t r = static_cast<uint64_t>(L.d0) * L.d1;
        if (r > std::numeric_limits<uint32_t>::max()) {
            return KvTensorStatus::ShapeOverflow;
        }
        rows = static_cast<uint32_t>(r);
        cols = L.d2;
    }
    if (max_wire_bytes < kKvTensorHeaderBytes) {
        return KvTensorStatus::ByteBudgetUnsatisfiable;
    }
    const uint64_t float_budget = (max_wire_bytes - kKvTensorHeaderBytes) / 4ull;
    const uint64_t floats_per_rank = static_cast<uint64_t>(rows) + cols;
    if (floats_per_rank == 0) return KvTensorStatus::ShapeOverflow;
    uint64_t r = float_budget / floats_per_rank;
    r = std::min<uint64_t>(r, std::min<uint64_t>(kKvTensorMaxRank,
                                                 std::min<uint64_t>(rows, cols)));
    if (r < 1) return KvTensorStatus::ByteBudgetUnsatisfiable;

    std::vector<double> a(static_cast<size_t>(rows) * cols);
    for (uint32_t i = 0; i < rows; ++i) {
        for (uint32_t j = 0; j < cols; ++j) {
            a[static_cast<size_t>(i) * cols + j] =
                static_cast<double>(data[static_cast<size_t>(i) * cols + j]);
        }
    }
    SvdResult sv;
    if (!jacobi_svd(a, rows, cols, 32, 1e-12, sv)) {
        return KvTensorStatus::DecompositionFailed;
    }
    std::vector<float> c0, c1;
    build_matrix_cores(sv, rows, cols, static_cast<uint32_t>(r), c0, c1);
    std::vector<float> rec;
    reconstruct_matrix_impl(c0.data(), c1.data(), rows, cols,
                            static_cast<uint32_t>(r), rec);
    double rel = 0.0, maxabs = 0.0;
    measure_error(data, rec, L.elements, rel, maxabs);
    out.ok = true;
    out.rank = static_cast<uint32_t>(r);
    out.stored_floats = floats_per_rank * r;
    out.wire_bytes = kKvTensorHeaderBytes + out.stored_floats * 4ull;
    out.rel_frobenius_error = rel;
    out.max_abs_error = maxabs;
    return KvTensorStatus::Ok;
}

KvTensorStatus kv_tensor_baseline_head_sharing(
        const float * data,
        const KvTensorShape & shape,
        uint64_t max_wire_bytes,
        KvTensorBaselineResult & out) {
    out = KvTensorBaselineResult{};
    if (data == nullptr) return KvTensorStatus::InvalidArgument;
    if (shape.matrix) return KvTensorStatus::ShapeMismatch;
    Layout L;
    KvTensorStatus st = resolve_layout(shape, KvTensorReshape::AsGiven, L);
    if (st != KvTensorStatus::Ok) return st;
    if (L.elements == 0) return KvTensorStatus::EmptyInput;
    for (uint64_t i = 0; i < L.elements; ++i) {
        if (!std::isfinite(data[i])) return KvTensorStatus::NonFiniteInput;
    }
    const uint32_t H = L.d0, T = L.d1, D = L.d2;
    const uint64_t HD = static_cast<uint64_t>(H) * D;
    if (HD > std::numeric_limits<uint32_t>::max()) {
        return KvTensorStatus::ShapeOverflow;
    }
    if (max_wire_bytes < kKvTensorHeaderBytes) {
        return KvTensorStatus::ByteBudgetUnsatisfiable;
    }
    const uint64_t float_budget = (max_wire_bytes - kKvTensorHeaderBytes) / 4ull;
    const uint64_t floats_per_rank = static_cast<uint64_t>(T) + HD;
    if (floats_per_rank == 0) return KvTensorStatus::ShapeOverflow;
    const uint64_t kmax = std::min<uint64_t>(T, HD);
    uint64_t r = float_budget / floats_per_rank;
    r = std::min<uint64_t>(r, std::min<uint64_t>(kKvTensorMaxRank, kmax));
    if (r < 1) return KvTensorStatus::ByteBudgetUnsatisfiable;

    // Stacked [T, H*D] with columns from all heads.
    std::vector<double> stacked(static_cast<size_t>(T) * HD, 0.0);
    for (uint32_t h = 0; h < H; ++h) {
        for (uint32_t t = 0; t < T; ++t) {
            for (uint32_t d = 0; d < D; ++d) {
                stacked[static_cast<size_t>(t) * HD + static_cast<size_t>(h) * D + d] =
                    static_cast<double>(
                        data[(static_cast<size_t>(h) * T + t) * D + d]);
            }
        }
    }
    SvdResult sv;
    if (!jacobi_svd(stacked, T, static_cast<uint32_t>(HD), 32, 1e-12, sv)) {
        return KvTensorStatus::DecompositionFailed;
    }
    const uint32_t rank = static_cast<uint32_t>(r);
    std::vector<float> U(static_cast<size_t>(T) * rank, 0.0f);
    for (uint32_t t = 0; t < T; ++t) {
        for (uint32_t a = 0; a < rank; ++a) {
            U[static_cast<size_t>(t) * rank + a] =
                static_cast<float>(sv.u[static_cast<size_t>(a) * T + t]);
        }
    }
    std::vector<float> V(static_cast<size_t>(H) * rank * D, 0.0f);
    for (uint32_t h = 0; h < H; ++h) {
        for (uint32_t a = 0; a < rank; ++a) {
            for (uint32_t d = 0; d < D; ++d) {
                double acc = 0.0;
                for (uint32_t t = 0; t < T; ++t) {
                    acc += static_cast<double>(U[static_cast<size_t>(t) * rank + a]) *
                           static_cast<double>(
                               data[(static_cast<size_t>(h) * T + t) * D + d]);
                }
                V[(static_cast<size_t>(h) * rank + a) * D + d] =
                    static_cast<float>(acc);
            }
        }
    }
    std::vector<float> rec(static_cast<size_t>(L.elements), 0.0f);
    for (uint32_t h = 0; h < H; ++h) {
        for (uint32_t t = 0; t < T; ++t) {
            for (uint32_t d = 0; d < D; ++d) {
                double acc = 0.0;
                for (uint32_t a = 0; a < rank; ++a) {
                    acc += static_cast<double>(U[static_cast<size_t>(t) * rank + a]) *
                           static_cast<double>(
                               V[(static_cast<size_t>(h) * rank + a) * D + d]);
                }
                rec[(static_cast<size_t>(h) * T + t) * D + d] =
                    static_cast<float>(acc);
            }
        }
    }
    double rel = 0.0, maxabs = 0.0;
    measure_error(data, rec, L.elements, rel, maxabs);
    out.ok = true;
    out.rank = rank;
    out.stored_floats = floats_per_rank * r;
    out.wire_bytes = kKvTensorHeaderBytes + out.stored_floats * 4ull;
    out.rel_frobenius_error = rel;
    out.max_abs_error = maxabs;
    return KvTensorStatus::Ok;
}

} // namespace kvtensor
} // namespace cyber_llama
