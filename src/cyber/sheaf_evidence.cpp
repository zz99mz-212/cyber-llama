// -----------------------------------------------------------------------------
// Exact discrete sheaf-cohomology evidence-consistency gate (cyber-llama, R153).
//
// Clean-room C++17, no external libraries, no network, no threads, no wall
// clock reads, classical CPU integer arithmetic only.
// See include/cyber_llama/sheaf_evidence.hpp for the model and the typed law.
// -----------------------------------------------------------------------------

#include "cyber_llama/sheaf_evidence.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace cyber_llama {
namespace sheaf {

namespace {

using i128 = __int128;

// Internal elimination arithmetic. Inputs are i64 (bounded by
// Limits::max_entry_abs); naive integer elimination can inflate intermediate
// coefficients far beyond the input size, so the SNF core runs in __int128 when
// the toolchain provides it. Every value that leaves the core is range-checked
// back into i64; anything that does not fit is typed NODATA:overflow.
#if defined(__SIZEOF_INT128__)
using Wide = __int128;
#else
using Wide = i64;
#endif

// Bounded exact arithmetic envelope for the wide core: two bits of headroom for
// the final checked product.
constexpr Wide kMaxWide = (Wide)1 << (sizeof(Wide) * 8 - 2);
constexpr i64 kMaxSafeEntry = (i64)1 << 62;
constexpr uint64_t kMaxSnfIterations = 200000;

bool add_i64(i64 a, i64 b, i64 & out) {
    return !__builtin_add_overflow(a, b, &out);
}
bool sub_i64(i64 a, i64 b, i64 & out) {
    return !__builtin_sub_overflow(a, b, &out);
}
bool add_w(Wide a, Wide b, Wide & out) {
    return !__builtin_add_overflow(a, b, &out);
}
bool mul_w(Wide a, Wide b, Wide & out) {
    return !__builtin_mul_overflow(a, b, &out);
}
bool in_envelope_w(Wide x) {
    return x <= kMaxWide && x >= -kMaxWide;
}
bool fits_i64(Wide x, i64 & out) {
    if (x > (Wide)std::numeric_limits<i64>::max() ||
        x < (Wide)std::numeric_limits<i64>::min()) {
        return false;
    }
    out = (i64)x;
    return true;
}
bool addmul_i128(i128 & acc, i64 a, i64 b) {
    i128 prod = 0;
    if (__builtin_mul_overflow((i128)a, (i128)b, &prod)) return false;
    if (__builtin_add_overflow(acc, prod, &acc)) return false;
    return true;
}
bool has_prefix(const std::string & s, std::string_view prefix) {
    return s.size() >= prefix.size() && s.compare(0, prefix.size(), prefix) == 0;
}

// -----------------------------------------------------------------------------
// SHA-256 (FIPS 180-4), self-contained and deterministic
// -----------------------------------------------------------------------------

struct Sha256 {
    uint32_t h[8];
    uint64_t bitlen = 0;
    uint8_t  buf[64];
    size_t   buflen = 0;

    static uint32_t rotr(uint32_t x, uint32_t n) {
        return (x >> n) | (x << (32 - n));
    }

    void init() {
        static const uint32_t iv[8] = {
            0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
            0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u};
        for (int i = 0; i < 8; ++i) h[i] = iv[i];
        bitlen = 0;
        buflen = 0;
    }

    void transform(const uint8_t * p) {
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
            w[i] = (uint32_t)p[4 * i] << 24 | (uint32_t)p[4 * i + 1] << 16 |
                   (uint32_t)p[4 * i + 2] << 8 | (uint32_t)p[4 * i + 3];
        }
        for (int i = 16; i < 64; ++i) {
            uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }

        uint32_t a = h[0], b = h[1], c = h[2], d = h[3];
        uint32_t e = h[4], f = h[5], g = h[6], hh = h[7];
        for (int i = 0; i < 64; ++i) {
            uint32_t s1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            uint32_t ch = (e & f) ^ (~e & g);
            uint32_t t1 = hh + s1 + ch + k[i] + w[i];
            uint32_t s0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            uint32_t t2 = s0 + maj;
            hh = g; g = f; f = e; e = d + t1;
            d = c; c = b; b = a; a = t1 + t2;
        }
        h[0] += a; h[1] += b; h[2] += c; h[3] += d;
        h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
    }

    void update(const uint8_t * data, size_t len) {
        bitlen += (uint64_t)len * 8u;
        while (len > 0) {
            size_t take = std::min(len, (size_t)(64 - buflen));
            for (size_t i = 0; i < take; ++i) buf[buflen + i] = data[i];
            buflen += take;
            data += take;
            len -= take;
            if (buflen == 64) {
                transform(buf);
                buflen = 0;
            }
        }
    }

    std::string final_hex() {
        const uint64_t bits = bitlen;
        uint8_t pad = 0x80;
        update(&pad, 1);
        uint8_t zero = 0;
        while (buflen != 56) update(&zero, 1);
        uint8_t lenbuf[8];
        for (int i = 0; i < 8; ++i) lenbuf[i] = (uint8_t)(bits >> (56 - 8 * i));
        update(lenbuf, 8);
        static const char * digits = "0123456789abcdef";
        std::string out;
        out.reserve(64);
        for (int i = 0; i < 8; ++i) {
            for (int j = 28; j >= 0; j -= 4) out.push_back(digits[(h[i] >> j) & 0xfu]);
        }
        return out;
    }
};

std::string sha256_of(std::string_view data) {
    Sha256 hash;
    hash.init();
    hash.update(reinterpret_cast<const uint8_t *>(data.data()), data.size());
    return hash.final_hex();
}

// -----------------------------------------------------------------------------
// Canonical serialization (length-prefixed, fixed field order)
// -----------------------------------------------------------------------------

void put_u64(std::string & out, uint64_t value) {
    out += std::to_string(value);
    out.push_back(';');
}
void put_i64(std::string & out, i64 value) {
    out += std::to_string(value);
    out.push_back(';');
}
void put_str(std::string & out, std::string_view value) {
    out += std::to_string(value.size());
    out.push_back(':');
    out.append(value.data(), value.size());
    out.push_back(';');
}
void put_matrix(std::string & out, const IntMatrix & matrix) {
    put_u64(out, matrix.rows);
    put_u64(out, matrix.cols);
    put_u64(out, matrix.values.size());
    for (i64 value : matrix.values) put_i64(out, value);
}

// -----------------------------------------------------------------------------
// Elementary integer row/column operations with overflow guards (wide core)
// -----------------------------------------------------------------------------

void swap_rows_w(std::vector<Wide> & a, uint32_t cols, uint32_t i, uint32_t j) {
    if (i == j) return;
    for (uint32_t c = 0; c < cols; ++c) {
        std::swap(a[(size_t)i * cols + c], a[(size_t)j * cols + c]);
    }
}
void swap_cols_w(std::vector<Wide> & a, uint32_t rows, uint32_t cols, uint32_t i, uint32_t j) {
    if (i == j) return;
    for (uint32_t r = 0; r < rows; ++r) {
        std::swap(a[(size_t)r * cols + i], a[(size_t)r * cols + j]);
    }
}
// row[dst] += factor * row[src]
bool row_axpy_w(std::vector<Wide> & a, uint32_t cols, uint32_t dst, uint32_t src, Wide factor) {
    for (uint32_t c = 0; c < cols; ++c) {
        Wide prod = 0;
        if (!mul_w(factor, a[(size_t)src * cols + c], prod)) return false;
        Wide sum = 0;
        if (!add_w(a[(size_t)dst * cols + c], prod, sum)) return false;
        if (!in_envelope_w(sum)) return false;
        a[(size_t)dst * cols + c] = sum;
    }
    return true;
}
// col[dst] += factor * col[src]
bool col_axpy_w(std::vector<Wide> & a, uint32_t rows, uint32_t cols, uint32_t dst, uint32_t src,
                Wide factor) {
    for (uint32_t r = 0; r < rows; ++r) {
        Wide prod = 0;
        if (!mul_w(factor, a[(size_t)r * cols + src], prod)) return false;
        Wide sum = 0;
        if (!add_w(a[(size_t)r * cols + dst], prod, sum)) return false;
        if (!in_envelope_w(sum)) return false;
        a[(size_t)r * cols + dst] = sum;
    }
    return true;
}

bool matvec_w(const std::vector<Wide> & m, uint32_t rows, uint32_t cols,
              const std::vector<Wide> & x, std::vector<Wide> & y) {
    if (x.size() != (size_t)cols || m.size() != (size_t)rows * cols) return false;
    y.assign(rows, 0);
    for (uint32_t r = 0; r < rows; ++r) {
        Wide acc = 0;
        for (uint32_t c = 0; c < cols; ++c) {
            Wide prod = 0;
            if (!mul_w(m[(size_t)r * cols + c], x[c], prod)) return false;
            Wide sum = 0;
            if (!add_w(acc, prod, sum)) return false;
            acc = sum;
        }
        y[r] = acc;
    }
    return true;
}

// -----------------------------------------------------------------------------
// Smith normal form over Z with tracked unimodular transforms
//
//   D = U * A * V,  U (m x m) and V (n x n) unimodular, D diagonal with
//   non-negative invariant factors d_0 | d_1 | ... | d_{rank-1}.
//
// Row operations update U and column operations update V. Elimination runs in
// the wide envelope (see Wide above); only range-checked values leave it.
// -----------------------------------------------------------------------------

struct SnfOutcome {
    bool              ok = true;
    std::string       status = "PASS";
    uint32_t          rank = 0;
    std::vector<i64>  invariants; // positive |d_i|
    std::vector<i64>  diagonal;   // signed d_i, used for exact back-substitution
    std::vector<Wide> u, v;       // unimodular transforms
};

SnfOutcome smith_normal_form(const std::vector<i64> & a_in, uint32_t m, uint32_t n) {
    SnfOutcome out;
    auto fail = [&out](const char * token) {
        out.ok = false;
        out.status = token;
    };

    if (a_in.size() != (size_t)m * n) {
        fail("RED:invalid-spec:system-shape");
        return out;
    }

    std::vector<Wide> a(a_in.begin(), a_in.end());
    out.u.assign((size_t)m * m, 0);
    out.v.assign((size_t)n * n, 0);
    for (uint32_t i = 0; i < m; ++i) out.u[(size_t)i * m + i] = 1;
    for (uint32_t i = 0; i < n; ++i) out.v[(size_t)i * n + i] = 1;

    const uint32_t mn = std::min(m, n);
    uint64_t iterations = 0;

    for (uint32_t k = 0; k < mn; ++k) {
        // Deterministic pivot: first non-zero in row-major order of the block.
        uint32_t pi = m;
        uint32_t pj = n;
        for (uint32_t i = k; i < m && pi == m; ++i) {
            for (uint32_t j = k; j < n; ++j) {
                if (a[(size_t)i * n + j] != 0) {
                    pi = i;
                    pj = j;
                    break;
                }
            }
        }
        if (pi == m) break;
        if (pi != k) {
            swap_rows_w(a, n, pi, k);
            swap_rows_w(out.u, m, pi, k);
        }
        if (pj != k) {
            swap_cols_w(a, m, n, pj, k);
            swap_cols_w(out.v, n, n, pj, k);
        }

        bool changed = true;
        while (changed) {
            if (++iterations > kMaxSnfIterations) {
                fail("NODATA:iteration-limit");
                return out;
            }
            changed = false;

            // Clear column k.
            for (uint32_t i = 0; i < m; ++i) {
                if (i == k) continue;
                const Wide x = a[(size_t)i * n + k];
                if (x == 0) continue;
                const Wide q = x / a[(size_t)k * n + k];
                if (q != 0) {
                    if (!row_axpy_w(a, n, i, k, -q) || !row_axpy_w(out.u, m, i, k, -q)) {
                        fail("NODATA:overflow");
                        return out;
                    }
                }
                if (a[(size_t)i * n + k] != 0) {
                    swap_rows_w(a, n, i, k);
                    swap_rows_w(out.u, m, i, k);
                    changed = true;
                    break;
                }
            }
            if (changed) continue;

            // Clear row k.
            for (uint32_t j = 0; j < n; ++j) {
                if (j == k) continue;
                const Wide x = a[(size_t)k * n + j];
                if (x == 0) continue;
                const Wide q = x / a[(size_t)k * n + k];
                if (q != 0) {
                    if (!col_axpy_w(a, m, n, j, k, -q) || !col_axpy_w(out.v, n, n, j, k, -q)) {
                        fail("NODATA:overflow");
                        return out;
                    }
                }
                if (a[(size_t)k * n + j] != 0) {
                    swap_cols_w(a, m, n, j, k);
                    swap_cols_w(out.v, n, n, j, k);
                    changed = true;
                    break;
                }
            }
            if (changed) continue;

            // Ensure the pivot divides the remaining block.
            for (uint32_t i = k + 1; i < m && !changed; ++i) {
                for (uint32_t j = k + 1; j < n; ++j) {
                    if (a[(size_t)i * n + j] % a[(size_t)k * n + k] != 0) {
                        if (!row_axpy_w(a, n, k, i, 1) || !row_axpy_w(out.u, m, k, i, 1)) {
                            fail("NODATA:overflow");
                            return out;
                        }
                        changed = true;
                        break;
                    }
                }
            }
        }
    }

    // The matrix must be diagonal now, with zero rows/columns beyond mn.
    for (uint32_t i = 0; i < m; ++i) {
        for (uint32_t j = 0; j < n; ++j) {
            if (i != j && a[(size_t)i * n + j] != 0) {
                fail("RED:internal-snf");
                return out;
            }
        }
    }
    for (uint32_t i = mn; i < m; ++i) {
        for (uint32_t j = 0; j < n; ++j) {
            if (a[(size_t)i * n + j] != 0) {
                fail("RED:internal-snf");
                return out;
            }
        }
    }
    for (uint32_t j = mn; j < n; ++j) {
        for (uint32_t i = 0; i < m; ++i) {
            if (a[(size_t)i * n + j] != 0) {
                fail("RED:internal-snf");
                return out;
            }
        }
    }

    for (uint32_t i = 0; i < mn; ++i) {
        Wide x = a[(size_t)i * n + i];
        const Wide signed_value = x;
        if (x < 0) x = -x;
        if (x != 0) {
            i64 magnitude = 0;
            i64 signed_i64 = 0;
            if (!fits_i64(x, magnitude) || !fits_i64(signed_value, signed_i64)) {
                fail("NODATA:overflow");
                return out;
            }
            out.invariants.push_back(magnitude);
            out.diagonal.push_back(signed_i64);
        }
    }
    out.rank = (uint32_t)out.invariants.size();
    for (uint32_t i = 0; i + 1 < out.rank; ++i) {
        if (out.invariants[i + 1] % out.invariants[i] != 0) {
            fail("RED:internal-snf");
            return out;
        }
    }
    return out;
}

// -----------------------------------------------------------------------------
// Exact system solve: consistency of A x = b over Z, plus a certificate
// -----------------------------------------------------------------------------

struct SystemSolution {
    bool              ok = true;
    std::string       status = "PASS";
    SnfOutcome        snf;
    std::vector<Wide> b_transformed;
    bool              consistent = true;
    bool              saturation_only = false;
    uint32_t          failing_row = 0;
    CertificateKind   certificate_kind = CertificateKind::Rational;
    i64               modulus = 0;
    std::vector<i64>  lambda;
    std::vector<i64>  section;
};

SystemSolution solve_system(const IntMatrix & a, const std::vector<i64> & b) {
    SystemSolution out;
    auto fail = [&out](const std::string & token) {
        out.ok = false;
        out.status = token;
    };

    if (a.values.size() != (size_t)a.rows * a.cols || b.size() != a.rows) {
        fail("RED:invalid-spec:system-shape");
        return out;
    }

    out.snf = smith_normal_form(a.values, a.rows, a.cols);
    if (!out.snf.ok) {
        fail(out.snf.status);
        return out;
    }

    const uint32_t m = a.rows;
    const uint32_t n = a.cols;
    const uint32_t rank = out.snf.rank;

    const std::vector<Wide> b_wide(b.begin(), b.end());
    if (!matvec_w(out.snf.u, m, m, b_wide, out.b_transformed)) {
        fail("NODATA:overflow");
        return out;
    }

    // Rational obstruction: a transformed row beyond the rank is non-zero.
    for (uint32_t i = rank; i < m; ++i) {
        if (out.b_transformed[i] != 0) {
            out.consistent = false;
            out.failing_row = i;
            out.certificate_kind = CertificateKind::Rational;
            out.lambda.resize(m);
            for (uint32_t j = 0; j < m; ++j) {
                if (!fits_i64(out.snf.u[(size_t)i * m + j], out.lambda[j])) {
                    fail("NODATA:overflow");
                    return out;
                }
            }
            return out;
        }
    }

    // Torsion obstruction: d_i does not divide b'_i.
    for (uint32_t i = 0; i < rank; ++i) {
        const i64 d = out.snf.invariants[i];
        if (out.b_transformed[i] % (Wide)d != 0) {
            out.consistent = false;
            out.saturation_only = true;
            out.failing_row = i;
            out.certificate_kind = CertificateKind::Modular;
            out.modulus = d;
            out.lambda.resize(m);
            for (uint32_t j = 0; j < m; ++j) {
                Wide x = out.snf.u[(size_t)i * m + j] % (Wide)d;
                if (x < 0) x += d;
                out.lambda[j] = (i64)x;
            }
            return out;
        }
    }

    // Consistent: x = V z with D z = b', using the signed diagonal.
    std::vector<Wide> y(n, 0);
    for (uint32_t i = 0; i < rank; ++i) {
        y[i] = out.b_transformed[i] / (Wide)out.snf.diagonal[i];
    }
    std::vector<Wide> x;
    if (!matvec_w(out.snf.v, n, n, y, x)) {
        fail("NODATA:overflow");
        return out;
    }
    out.section.resize(n);
    for (uint32_t j = 0; j < n; ++j) {
        if (!fits_i64(x[j], out.section[j])) {
            fail("NODATA:overflow");
            return out;
        }
    }
    return out;
}

// -----------------------------------------------------------------------------
// Graph controls: iterative Tarjan SCC and union-find components
// -----------------------------------------------------------------------------

uint32_t tarjan_components(uint32_t n, std::vector<std::pair<uint32_t, uint32_t>> arcs,
                           std::vector<uint32_t> * component_of = nullptr) {
    std::sort(arcs.begin(), arcs.end());
    arcs.erase(std::unique(arcs.begin(), arcs.end()), arcs.end());
    std::vector<std::vector<uint32_t>> adj(n);
    for (const auto & arc : arcs) adj[arc.first].push_back(arc.second);

    std::vector<int64_t> index(n, -1);
    std::vector<int64_t> low(n, 0);
    std::vector<char> on_stack(n, 0);
    std::vector<uint32_t> stack;
    struct Frame {
        uint32_t vertex;
        uint32_t next;
    };
    std::vector<Frame> frames;
    int64_t next_index = 0;
    uint32_t components = 0;
    if (component_of != nullptr) component_of->assign(n, 0);

    for (uint32_t root = 0; root < n; ++root) {
        if (index[root] >= 0) continue;
        index[root] = next_index;
        low[root] = next_index;
        ++next_index;
        stack.push_back(root);
        on_stack[root] = 1;
        frames.push_back(Frame{root, 0});
        while (!frames.empty()) {
            const uint32_t v = frames.back().vertex;
            if (frames.back().next < adj[v].size()) {
                const uint32_t w = adj[v][frames.back().next++];
                if (index[w] < 0) {
                    index[w] = next_index;
                    low[w] = next_index;
                    ++next_index;
                    stack.push_back(w);
                    on_stack[w] = 1;
                    frames.push_back(Frame{w, 0});
                } else if (on_stack[w] != 0) {
                    low[v] = std::min(low[v], index[w]);
                }
            } else {
                if (low[v] == index[v]) {
                    while (true) {
                        const uint32_t w = stack.back();
                        stack.pop_back();
                        on_stack[w] = 0;
                        if (component_of != nullptr) (*component_of)[w] = components;
                        if (w == v) break;
                    }
                    ++components;
                }
                frames.pop_back();
                if (!frames.empty()) {
                    const uint32_t parent = frames.back().vertex;
                    low[parent] = std::min(low[parent], low[v]);
                }
            }
        }
    }
    return components;
}

uint32_t union_find_components(uint32_t n, const std::vector<Edge> & edges) {
    std::vector<uint32_t> parent(n);
    for (uint32_t i = 0; i < n; ++i) parent[i] = i;
    auto find_root = [&parent](uint32_t x) {
        while (parent[x] != x) {
            parent[x] = parent[parent[x]];
            x = parent[x];
        }
        return x;
    };
    for (const Edge & e : edges) {
        const uint32_t a = find_root(e.u);
        const uint32_t b = find_root(e.v);
        if (a != b) parent[a] = b;
    }
    uint32_t count = 0;
    for (uint32_t i = 0; i < n; ++i) {
        if (find_root(i) == i) ++count;
    }
    return count;
}

// Per-edge local solvability of R_v x_v - R_u x_u = rhs_e.
SystemSolution solve_local_edge(const SheafSpec & spec, const Edge & e) {
    const Stalk & su = spec.vertices[e.u];
    const Stalk & sv = spec.vertices[e.v];
    IntMatrix local;
    local.rows = e.dim;
    local.cols = su.dim + sv.dim;
    local.values.assign((size_t)local.rows * local.cols, 0);
    for (uint32_t r = 0; r < e.dim; ++r) {
        for (uint32_t c = 0; c < su.dim; ++c) local.values[(size_t)r * local.cols + c] = -e.restrict_u.at(r, c);
        for (uint32_t c = 0; c < sv.dim; ++c) local.values[(size_t)r * local.cols + su.dim + c] = e.restrict_v.at(r, c);
    }
    std::vector<i64> rhs(e.dim, 0);
    if (e.constraint == EdgeConstraint::RequiredDiff) rhs = e.rhs;
    return solve_system(local, rhs);
}

} // namespace

// -----------------------------------------------------------------------------
// Public: basic types
// -----------------------------------------------------------------------------

i64 IntMatrix::at(uint32_t r, uint32_t c) const noexcept {
    if (r >= rows || c >= cols) return 0;
    const size_t idx = (size_t)r * cols + c;
    return idx < values.size() ? values[idx] : 0;
}

IntMatrix identity_matrix(uint32_t dim) {
    IntMatrix out;
    out.rows = dim;
    out.cols = dim;
    out.values.assign((size_t)dim * dim, 0);
    for (uint32_t i = 0; i < dim; ++i) out.values[(size_t)i * dim + i] = 1;
    return out;
}

IntMatrix zero_matrix(uint32_t rows, uint32_t cols) {
    IntMatrix out;
    out.rows = rows;
    out.cols = cols;
    out.values.assign((size_t)rows * cols, 0);
    return out;
}

const char * edge_constraint_name(EdgeConstraint constraint) noexcept {
    switch (constraint) {
        case EdgeConstraint::Equal: return "equal";
        case EdgeConstraint::RequiredDiff: return "required-diff";
    }
    return "unknown";
}

const char * code_name(Code code) noexcept {
    switch (code) {
        case Code::Pass: return "pass";
        case Code::Contradiction: return "contradiction";
        case Code::NoData: return "no-data";
        case Code::Red: return "red";
    }
    return "unknown";
}

const char * certificate_kind_name(CertificateKind kind) noexcept {
    switch (kind) {
        case CertificateKind::Rational: return "rational";
        case CertificateKind::Modular: return "modular";
    }
    return "unknown";
}

std::string sha256_hex(std::string_view data) {
    return sha256_of(data);
}

// -----------------------------------------------------------------------------
// Public: validation
// -----------------------------------------------------------------------------

Validation validate(const SheafSpec & spec) {
    auto red = [](const std::string & token) {
        Validation v;
        v.code = Code::Red;
        v.status = token;
        return v;
    };
    auto nodata = [](const std::string & token) {
        Validation v;
        v.code = Code::NoData;
        v.status = token;
        return v;
    };
    auto ok = []() {
        Validation v;
        return v;
    };

    const Limits & lim = spec.limits;
    if (lim.max_vertices == 0 || lim.max_edges == 0 || lim.max_vertex_dim == 0 ||
        lim.max_edge_dim == 0 || lim.max_total_c0 == 0 || lim.max_total_c1 == 0 ||
        lim.max_entry_abs <= 0 || lim.max_entry_abs > kMaxSafeEntry) {
        return red("RED:invalid-limits");
    }
    if (spec.vertices.size() > lim.max_vertices) return nodata("NODATA:size-exceeded:vertices");
    if (spec.edges.size() > lim.max_edges) return nodata("NODATA:size-exceeded:edges");
    if (spec.vertices.empty() && spec.edges.empty()) return nodata("NODATA:empty-graph");

    for (size_t i = 0; i < spec.vertices.size(); ++i) {
        const Stalk & s = spec.vertices[i];
        if (s.id.empty()) return red("RED:invalid-spec:vertex-id");
        for (size_t j = 0; j < i; ++j) {
            if (spec.vertices[j].id == s.id) return red("RED:invalid-spec:duplicate-vertex-id");
        }
        if (s.dim > lim.max_vertex_dim) return nodata("NODATA:size-exceeded:vertex-dim");
        if (s.dim == 0) return nodata("NODATA:unknown-stalk:" + s.id);
    }

    uint64_t total_c0 = 0;
    for (const Stalk & s : spec.vertices) total_c0 += s.dim;
    if (total_c0 > lim.max_total_c0) return nodata("NODATA:size-exceeded:c0");
    if (total_c0 == 0) return nodata("NODATA:empty-stalks");

    auto check_map = [&](const IntMatrix & map, uint32_t want_rows, uint32_t want_cols,
                         const char * missing, const char * invalid) -> Validation {
        if (want_rows == 0 || want_cols == 0) {
            if (map.values.empty()) return ok();
            return red(invalid);
        }
        if (map.rows == 0 && map.cols == 0 && map.values.empty()) return nodata(missing);
        if (map.rows != want_rows || map.cols != want_cols ||
            map.values.size() != (size_t)want_rows * want_cols) {
            return red(invalid);
        }
        return ok();
    };

    uint64_t total_c1 = 0;
    for (size_t i = 0; i < spec.edges.size(); ++i) {
        const Edge & e = spec.edges[i];
        if (e.id.empty()) return red("RED:invalid-spec:edge-id");
        for (size_t j = 0; j < i; ++j) {
            if (spec.edges[j].id == e.id) return red("RED:invalid-spec:duplicate-edge-id");
        }
        if (e.u >= spec.vertices.size() || e.v >= spec.vertices.size()) {
            return nodata("NODATA:unknown-vertex");
        }
        if (e.dim > lim.max_edge_dim) return nodata("NODATA:size-exceeded:edge-dim");

        const Stalk & su = spec.vertices[e.u];
        const Stalk & sv = spec.vertices[e.v];
        Validation mu = check_map(e.restrict_u, e.dim, su.dim,
                                  "NODATA:missing-restriction-map",
                                  "RED:invalid-spec:restrict-u-shape");
        if (!mu.ok()) return mu;
        Validation mv = check_map(e.restrict_v, e.dim, sv.dim,
                                  "NODATA:missing-restriction-map",
                                  "RED:invalid-spec:restrict-v-shape");
        if (!mv.ok()) return mv;

        for (i64 x : e.restrict_u.values) {
            if (x > lim.max_entry_abs || x < -lim.max_entry_abs) return nodata("NODATA:nonfinite");
        }
        for (i64 x : e.restrict_v.values) {
            if (x > lim.max_entry_abs || x < -lim.max_entry_abs) return nodata("NODATA:nonfinite");
        }

        if (e.constraint == EdgeConstraint::Equal) {
            if (!e.rhs.empty()) {
                if (e.rhs.size() != e.dim) return red("RED:invalid-spec:rhs-shape");
                for (i64 x : e.rhs) {
                    if (x != 0) return red("RED:invalid-spec:equal-edge-rhs");
                }
            }
        } else {
            if (e.rhs.size() != e.dim) return nodata("NODATA:missing-rhs");
            for (i64 x : e.rhs) {
                if (x > lim.max_entry_abs || x < -lim.max_entry_abs) return nodata("NODATA:nonfinite");
            }
        }
        total_c1 += e.dim;
    }
    if (total_c1 > lim.max_total_c1) return nodata("NODATA:size-exceeded:c1");
    return ok();
}

// -----------------------------------------------------------------------------
// Public: coboundary assembly
// -----------------------------------------------------------------------------

bool build_coboundary(const SheafSpec & spec, Coboundary & out, std::string & status) {
    const Validation val = validate(spec);
    if (!val.ok()) {
        status = val.status;
        return false;
    }

    const uint32_t nv = (uint32_t)spec.vertices.size();
    const uint32_t ne = (uint32_t)spec.edges.size();
    out.vertex_offset.assign((size_t)nv + 1, 0);
    for (uint32_t i = 0; i < nv; ++i) out.vertex_offset[i + 1] = out.vertex_offset[i] + spec.vertices[i].dim;
    out.edge_offset.assign((size_t)ne + 1, 0);
    for (uint32_t i = 0; i < ne; ++i) out.edge_offset[i + 1] = out.edge_offset[i] + spec.edges[i].dim;

    const uint32_t n0 = out.vertex_offset[nv];
    const uint32_t n1 = out.edge_offset[ne];
    out.delta0.rows = n1;
    out.delta0.cols = n0;
    out.delta0.values.assign((size_t)n1 * n0, 0);
    out.rhs.assign(n1, 0);

    for (uint32_t ei = 0; ei < ne; ++ei) {
        const Edge & e = spec.edges[ei];
        const uint32_t row_base = out.edge_offset[ei];
        const uint32_t col_u = out.vertex_offset[e.u];
        const uint32_t col_v = out.vertex_offset[e.v];
        for (uint32_t r = 0; r < e.dim; ++r) {
            for (uint32_t c = 0; c < spec.vertices[e.u].dim; ++c) {
                i64 & slot = out.delta0.values[(size_t)(row_base + r) * n0 + col_u + c];
                i64 next = 0;
                if (!sub_i64(slot, e.restrict_u.at(r, c), next)) {
                    status = "NODATA:overflow";
                    return false;
                }
                slot = next;
            }
            for (uint32_t c = 0; c < spec.vertices[e.v].dim; ++c) {
                i64 & slot = out.delta0.values[(size_t)(row_base + r) * n0 + col_v + c];
                i64 next = 0;
                if (!add_i64(slot, e.restrict_v.at(r, c), next)) {
                    status = "NODATA:overflow";
                    return false;
                }
                slot = next;
            }
            out.rhs[row_base + r] =
                e.constraint == EdgeConstraint::RequiredDiff ? e.rhs[r] : 0;
        }
    }
    return true;
}

// -----------------------------------------------------------------------------
// Public: canonical digest
// -----------------------------------------------------------------------------

std::string spec_digest(const SheafSpec & spec) {
    std::string out;
    put_str(out, "sheaf-evidence-spec-v1");
    put_str(out, spec.name);
    put_u64(out, spec.vertices.size());
    for (const Stalk & s : spec.vertices) {
        put_str(out, s.id);
        put_u64(out, s.dim);
    }
    put_u64(out, spec.edges.size());
    for (const Edge & e : spec.edges) {
        put_str(out, e.id);
        put_u64(out, e.u);
        put_u64(out, e.v);
        put_u64(out, e.dim);
        put_str(out, edge_constraint_name(e.constraint));
        put_matrix(out, e.restrict_u);
        put_matrix(out, e.restrict_v);
        put_u64(out, e.rhs.size());
        for (i64 x : e.rhs) put_i64(out, x);
    }
    put_u64(out, spec.limits.max_vertices);
    put_u64(out, spec.limits.max_edges);
    put_u64(out, spec.limits.max_vertex_dim);
    put_u64(out, spec.limits.max_edge_dim);
    put_u64(out, spec.limits.max_total_c0);
    put_u64(out, spec.limits.max_total_c1);
    put_i64(out, spec.limits.max_entry_abs);
    return sha256_hex(out);
}

// -----------------------------------------------------------------------------
// Public: independent certificate verification (no SNF, no solver reuse)
// -----------------------------------------------------------------------------

CertificateCheck verify_certificate(const SheafSpec & spec, const Certificate & certificate) {
    CertificateCheck out;
    auto reject = [&out](const char * token, const char * detail) {
        out.ok = false;
        out.status = token;
        out.detail = detail;
        return out;
    };

    const Validation val = validate(spec);
    if (!val.ok()) {
        out.status = val.status;
        out.detail = "spec does not validate";
        return out;
    }
    if (certificate.target_digest != spec_digest(spec)) {
        return reject("RED:certificate-target-mismatch", "certificate is not bound to this spec");
    }

    Coboundary cob;
    std::string status;
    if (!build_coboundary(spec, cob, status)) {
        out.status = status;
        out.detail = "coboundary assembly failed";
        return out;
    }
    const uint32_t m = cob.delta0.rows;
    const uint32_t n = cob.delta0.cols;
    if (certificate.lambda.size() != m) {
        return reject("RED:certificate-invalid", "lambda has the wrong length");
    }

    if (certificate.kind == CertificateKind::Rational) {
        for (uint32_t j = 0; j < n; ++j) {
            i128 acc = 0;
            for (uint32_t i = 0; i < m; ++i) {
                if (!addmul_i128(acc, certificate.lambda[i], cob.delta0.values[(size_t)i * n + j])) {
                    out.status = "NODATA:overflow";
                    out.detail = "certificate arithmetic overflowed";
                    return out;
                }
            }
            if (acc != 0) return reject("RED:certificate-invalid", "lambda is not in the left kernel");
        }
        i128 bacc = 0;
        for (uint32_t i = 0; i < m; ++i) {
            if (!addmul_i128(bacc, certificate.lambda[i], cob.rhs[i])) {
                out.status = "NODATA:overflow";
                out.detail = "certificate arithmetic overflowed";
                return out;
            }
        }
        if (bacc == 0) return reject("RED:certificate-invalid", "lambda does not separate rhs");
        out.ok = true;
        out.status = "PASS";
        return out;
    }

    if (certificate.kind == CertificateKind::Modular) {
        const i64 q = certificate.modulus;
        if (q < 2) return reject("RED:certificate-invalid", "modulus must be >= 2");
        for (i64 x : certificate.lambda) {
            if (x < 0 || x >= q) return reject("RED:certificate-invalid", "residue out of range");
        }
        for (uint32_t j = 0; j < n; ++j) {
            i128 acc = 0;
            for (uint32_t i = 0; i < m; ++i) {
                if (!addmul_i128(acc, certificate.lambda[i], cob.delta0.values[(size_t)i * n + j])) {
                    out.status = "NODATA:overflow";
                    out.detail = "certificate arithmetic overflowed";
                    return out;
                }
            }
            if (acc % (i128)q != 0) {
                return reject("RED:certificate-invalid", "lambda is not in the kernel modulo q");
            }
        }
        i128 bacc = 0;
        for (uint32_t i = 0; i < m; ++i) {
            if (!addmul_i128(bacc, certificate.lambda[i], cob.rhs[i])) {
                out.status = "NODATA:overflow";
                out.detail = "certificate arithmetic overflowed";
                return out;
            }
        }
        if (bacc % (i128)q == 0) {
            return reject("RED:certificate-invalid", "lambda does not separate rhs modulo q");
        }
        out.ok = true;
        out.status = "PASS";
        return out;
    }

    return reject("RED:certificate-invalid", "unknown certificate kind");
}

CertificateCheck verify_global_section(const SheafSpec & spec,
                                       const std::vector<i64> & section) {
    CertificateCheck out;
    const Validation val = validate(spec);
    if (!val.ok()) {
        out.status = val.status;
        out.detail = "spec does not validate";
        return out;
    }
    Coboundary cob;
    std::string status;
    if (!build_coboundary(spec, cob, status)) {
        out.status = status;
        out.detail = "coboundary assembly failed";
        return out;
    }
    const uint32_t m = cob.delta0.rows;
    const uint32_t n = cob.delta0.cols;
    if (section.size() != n) {
        out.status = "RED:section-invalid";
        out.detail = "section has the wrong length";
        return out;
    }
    for (uint32_t i = 0; i < m; ++i) {
        i128 acc = 0;
        for (uint32_t j = 0; j < n; ++j) {
            if (!addmul_i128(acc, cob.delta0.values[(size_t)i * n + j], section[j])) {
                out.status = "NODATA:overflow";
                out.detail = "section arithmetic overflowed";
                return out;
            }
        }
        if (acc != (i128)cob.rhs[i]) {
            out.status = "RED:section-invalid";
            out.detail = "A x != rhs at row " + std::to_string(i);
            return out;
        }
    }
    out.ok = true;
    out.status = "PASS";
    return out;
}

// -----------------------------------------------------------------------------
// Public: matched controls
// -----------------------------------------------------------------------------

ControlReport run_controls(const SheafSpec & spec, const Cohomology & cohomology) {
    ControlReport rep;
    if (cohomology.c0_dim == 0) {
        rep.status = "NODATA:not-run";
        return rep;
    }

    const uint32_t nv = (uint32_t)spec.vertices.size();

    // 1. Components: iterative Tarjan SCC on the bidirected graph vs union-find.
    std::vector<std::pair<uint32_t, uint32_t>> arcs;
    for (const Edge & e : spec.edges) {
        arcs.push_back({e.u, e.v});
        if (e.u != e.v) arcs.push_back({e.v, e.u});
    }
    std::vector<uint32_t> component_of;
    rep.tarjan_components = tarjan_components(nv, arcs, &component_of);
    rep.union_find_components = union_find_components(nv, spec.edges);
    rep.components_agree = rep.tarjan_components == rep.union_find_components &&
                           rep.tarjan_components == cohomology.components;

    // 2. Matched identity-map control: the constant sheaf. Its cohomology has a
    //    closed form from the components (H^0 = d*components,
    //    H^1 = d*cycle-rank), so it checks the SNF solver itself.
    bool identity_applicable = true;
    for (const Edge & e : spec.edges) {
        if (e.dim != spec.vertices[e.u].dim || e.dim != spec.vertices[e.v].dim) {
            identity_applicable = false;
            break;
        }
    }
    rep.identity_applicable = identity_applicable;
    if (identity_applicable) {
        SheafSpec control = spec;
        for (Edge & e : control.edges) {
            e.restrict_u = identity_matrix(spec.vertices[e.u].dim);
            e.restrict_v = identity_matrix(spec.vertices[e.v].dim);
            e.constraint = EdgeConstraint::Equal;
            e.rhs.clear();
        }
        Coboundary cob;
        std::string status;
        if (!build_coboundary(control, cob, status)) {
            rep.identity_status = status;
        } else {
            const SystemSolution sol = solve_system(cob.delta0, cob.rhs);
            if (!sol.ok) {
                rep.identity_status = sol.status;
            } else {
                const uint32_t nc = rep.tarjan_components;
                std::vector<uint32_t> vcount(nc, 0);
                std::vector<uint32_t> ecount(nc, 0);
                std::vector<i64> dim(nc, 0);
                for (uint32_t v = 0; v < nv; ++v) {
                    ++vcount[component_of[v]];
                    dim[component_of[v]] = spec.vertices[v].dim;
                }
                for (const Edge & e : spec.edges) ++ecount[component_of[e.u]];

                uint64_t expected_rank = 0;
                uint64_t expected_h0 = 0;
                uint64_t expected_h1 = 0;
                bool uniform = true;
                for (uint32_t c = 0; c < nc; ++c) {
                    for (uint32_t v = 0; v < nv; ++v) {
                        if (component_of[v] == c && spec.vertices[v].dim != dim[c]) uniform = false;
                    }
                    const uint64_t d = (uint64_t)dim[c];
                    expected_rank += d * ((uint64_t)vcount[c] - 1);
                    expected_h0 += d;
                    expected_h1 += d * ((uint64_t)ecount[c] + 1 - (uint64_t)vcount[c]);
                }
                rep.identity_expected_rank = (uint32_t)expected_rank;
                rep.identity_expected_h0 = (uint32_t)expected_h0;
                rep.identity_expected_h1 = (uint32_t)expected_h1;
                rep.identity_snf_rank = sol.snf.rank;
                rep.identity_snf_h0 = cob.delta0.cols - sol.snf.rank;
                rep.identity_snf_h1 = cob.delta0.rows - sol.snf.rank;
                rep.identity_rank_agrees =
                    uniform && rep.identity_snf_rank == rep.identity_expected_rank &&
                    rep.identity_snf_h0 == rep.identity_expected_h0 &&
                    rep.identity_snf_h1 == rep.identity_expected_h1;
                rep.identity_status = rep.identity_rank_agrees ? "PASS" : "RED:control-mismatch";
            }
        }
    } else {
        rep.identity_status = "NODATA:control-identity-not-applicable";
    }

    // 3. Local-consistency control: every edge alone vs the global verdict.
    std::string local_status = "PASS";
    for (uint32_t ei = 0; ei < spec.edges.size(); ++ei) {
        const SystemSolution local = solve_local_edge(spec, spec.edges[ei]);
        if (!local.ok) {
            local_status = local.status;
            break;
        }
        if (!local.consistent) rep.locally_inconsistent_edges.push_back(ei);
    }
    rep.locally_consistent = rep.locally_inconsistent_edges.empty();
    const bool global_consistent =
        cohomology.has_global_section && !cohomology.inconsistent;
    rep.local_global_agree = !global_consistent || rep.locally_consistent;

    if (!rep.components_agree || !rep.local_global_agree ||
        (identity_applicable && !rep.identity_rank_agrees)) {
        rep.status = "RED:control-mismatch";
    } else if (!has_prefix(local_status, "PASS")) {
        rep.status = local_status;
    } else if (!identity_applicable) {
        rep.status = "NODATA:control-identity-not-applicable";
    } else {
        rep.status = "PASS";
    }
    return rep;
}

// -----------------------------------------------------------------------------
// Public: receipt
// -----------------------------------------------------------------------------

std::string canonical_receipt(const GateResult & result) {
    std::string out;
    put_str(out, "sheaf-evidence-receipt-v1");
    put_str(out, result.status);
    put_u64(out, (uint64_t)(int64_t)result.code);
    put_str(out, result.spec_digest);

    const Cohomology & c = result.cohomology;
    put_u64(out, c.c0_dim);
    put_u64(out, c.c1_dim);
    put_u64(out, c.delta0_rank);
    put_u64(out, c.h0_dim);
    put_u64(out, c.h1_free_rank);
    put_u64(out, c.torsion_invariants.size());
    for (i64 d : c.torsion_invariants) put_i64(out, d);
    put_u64(out, c.components);
    put_u64(out, c.inconsistent ? 1 : 0);
    put_u64(out, c.b_in_saturation ? 1 : 0);
    put_u64(out, c.has_global_section ? 1 : 0);
    put_u64(out, c.global_section.size());
    for (i64 x : c.global_section) put_i64(out, x);

    put_u64(out, result.certificates.size());
    for (const Certificate & cert : result.certificates) {
        put_str(out, certificate_kind_name(cert.kind));
        put_i64(out, cert.modulus);
        put_u64(out, cert.torsion ? 1 : 0);
        put_str(out, cert.target_digest);
        put_u64(out, cert.lambda.size());
        for (i64 x : cert.lambda) put_i64(out, x);
    }

    const ControlReport & k = result.controls;
    put_str(out, k.status);
    put_u64(out, k.identity_applicable ? 1 : 0);
    put_str(out, k.identity_status);
    put_u64(out, k.tarjan_components);
    put_u64(out, k.union_find_components);
    put_u64(out, k.components_agree ? 1 : 0);
    put_u64(out, k.identity_expected_rank);
    put_u64(out, k.identity_expected_h0);
    put_u64(out, k.identity_expected_h1);
    put_u64(out, k.identity_snf_rank);
    put_u64(out, k.identity_snf_h0);
    put_u64(out, k.identity_snf_h1);
    put_u64(out, k.identity_rank_agrees ? 1 : 0);
    put_u64(out, k.locally_consistent ? 1 : 0);
    put_u64(out, k.locally_inconsistent_edges.size());
    for (uint32_t e : k.locally_inconsistent_edges) put_u64(out, e);
    put_u64(out, k.local_global_agree ? 1 : 0);
    return out;
}

// -----------------------------------------------------------------------------
// Public: the gate
// -----------------------------------------------------------------------------

GateResult evaluate(const SheafSpec & spec) {
    GateResult result;
    result.spec_digest = spec_digest(spec);

    auto finish = [&result]() {
        result.receipt = canonical_receipt(result);
        result.receipt_digest = sha256_hex(result.receipt);
        return result;
    };

    const Validation val = validate(spec);
    if (!val.ok()) {
        result.code = val.code;
        result.status = val.status;
        return finish();
    }

    Coboundary cob;
    std::string status;
    if (!build_coboundary(spec, cob, status)) {
        result.code = has_prefix(status, "RED:") ? Code::Red : Code::NoData;
        result.status = status;
        return finish();
    }

    const SystemSolution sol = solve_system(cob.delta0, cob.rhs);
    if (!sol.ok) {
        result.code = has_prefix(sol.status, "RED:") ? Code::Red : Code::NoData;
        result.status = sol.status;
        return finish();
    }

    Cohomology & co = result.cohomology;
    co.c0_dim = cob.delta0.cols;
    co.c1_dim = cob.delta0.rows;
    co.delta0_rank = sol.snf.rank;
    co.h0_dim = co.c0_dim - co.delta0_rank;
    co.h1_free_rank = co.c1_dim - co.delta0_rank;
    for (i64 d : sol.snf.invariants) {
        if (d > 1) co.torsion_invariants.push_back(d);
    }
    co.components = union_find_components((uint32_t)spec.vertices.size(), spec.edges);
    co.inconsistent = !sol.consistent;
    co.b_in_saturation = sol.saturation_only;

    if (sol.consistent) {
        co.has_global_section = true;
        co.global_section = sol.section;
        const CertificateCheck section_check = verify_global_section(spec, co.global_section);
        if (!section_check.ok) {
            result.code = Code::Red;
            result.status = "RED:internal-section-invalid";
            co.has_global_section = false;
            co.global_section.clear();
            return finish();
        }
        result.code = Code::Pass;
        result.status = "PASS";
    } else {
        Certificate cert;
        cert.kind = sol.certificate_kind;
        cert.modulus = sol.modulus;
        cert.lambda = sol.lambda;
        cert.torsion = sol.saturation_only;
        cert.target_digest = result.spec_digest;
        const CertificateCheck cert_check = verify_certificate(spec, cert);
        if (!cert_check.ok) {
            result.code = Code::Red;
            result.status = "RED:internal-certificate-invalid";
            return finish();
        }
        result.certificates.push_back(cert);
        result.code = Code::Contradiction;
        result.status = "CONTRADICTION";
    }

    result.controls = run_controls(spec, co);
    if (has_prefix(result.controls.status, "RED:")) {
        result.code = Code::Red;
        result.status = result.controls.status;
    }
    return finish();
}

// -----------------------------------------------------------------------------
// Public: section slicing
// -----------------------------------------------------------------------------

std::vector<std::vector<i64>> split_section(const SheafSpec & spec,
                                           const std::vector<i64> & section) {
    uint64_t total = 0;
    for (const Stalk & s : spec.vertices) total += s.dim;
    if (section.size() != total) return {};
    std::vector<std::vector<i64>> out;
    out.reserve(spec.vertices.size());
    size_t offset = 0;
    for (const Stalk & s : spec.vertices) {
        out.emplace_back(section.begin() + (ptrdiff_t)offset,
                         section.begin() + (ptrdiff_t)(offset + s.dim));
        offset += s.dim;
    }
    return out;
}

} // namespace sheaf
} // namespace cyber_llama
