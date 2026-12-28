// SHARD-KV prototype: Spectral-Hadamard Adaptive Residual Decomposition.
// Classical CPU numerical codec, C++17 standard library only.
// No quantum algorithm or quantum speedup claim is made.

#include "cyber_llama/shard_kv.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <iomanip>
#include <limits>
#include <locale>
#include <queue>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace cyber_llama {
namespace shardkv {

namespace {

constexpr uint8_t  kMagic[4] = { 'S', 'H', 'K', 'V' };
constexpr uint16_t kWireVersion = 1;
constexpr uint8_t  kCodecHybrid = 0;
constexpr uint8_t  kCodecRaw = 1;

constexpr uint8_t kFlagRotated = 1u << 0;
constexpr uint8_t kFlagChannelNorm = 1u << 1;
constexpr uint8_t kFlagBase = 1u << 2;
constexpr uint8_t kFlagResidualFwht = 1u << 3;
constexpr uint8_t kFlagQjl = 1u << 4;
constexpr uint8_t kFlagFallback = 1u << 5;
constexpr uint8_t kKnownFlags =
        kFlagRotated | kFlagChannelNorm | kFlagBase | kFlagResidualFwht |
        kFlagQjl | kFlagFallback;

constexpr uint32_t kMaxRankHard = 64;
constexpr uint32_t kMaxGroupSize = 4096;
constexpr uint32_t kMaxGroupBits = 12;
constexpr uint32_t kMaxQjlProjections = 256;
constexpr uint32_t kHardMaxTokens = 65536;
constexpr uint32_t kHardMaxDim = 1024;
constexpr uint64_t kHardMaxElements = 16ULL * 1024ULL * 1024ULL;
constexpr uint32_t kMaxJacobiDim = 256;
constexpr uint64_t kFnvOffsetBasis = 14695981039346656037ULL;
constexpr uint64_t kFnvPrime = 1099511628211ULL;

// ---------------------------------------------------------------------------
// SHA-256 (FIPS 180-4, clean-room)
// ---------------------------------------------------------------------------

struct Sha256 {
    uint32_t state[8];
    uint64_t total;
    uint8_t  buf[64];
    size_t   buf_len;

    void init() {
        state[0] = 0x6a09e667u; state[1] = 0xbb67ae85u;
        state[2] = 0x3c6ef372u; state[3] = 0xa54ff53au;
        state[4] = 0x510e527fu; state[5] = 0x9b05688cu;
        state[6] = 0x1f83d9abu; state[7] = 0x5be0cd19u;
        total = 0;
        buf_len = 0;
    }

    static uint32_t rotr(uint32_t x, uint32_t n) {
        return (x >> n) | (x << (32u - n));
    }

    void block(const uint8_t * p) {
        static const uint32_t K[64] = {
            0x428a2f98u,0x71374491u,0xb5c0fbcfu,0xe9b5dba5u,
            0x3956c25bu,0x59f111f1u,0x923f82a4u,0xab1c5ed5u,
            0xd807aa98u,0x12835b01u,0x243185beu,0x550c7dc3u,
            0x72be5d74u,0x80deb1feu,0x9bdc06a7u,0xc19bf174u,
            0xe49b69c1u,0xefbe4786u,0x0fc19dc6u,0x240ca1ccu,
            0x2de92c6fu,0x4a7484aau,0x5cb0a9dcu,0x76f988dau,
            0x983e5152u,0xa831c66du,0xb00327c8u,0xbf597fc7u,
            0xc6e00bf3u,0xd5a79147u,0x06ca6351u,0x14292967u,
            0x27b70a85u,0x2e1b2138u,0x4d2c6dfcu,0x53380d13u,
            0x650a7354u,0x766a0abbu,0x81c2c92eu,0x92722c85u,
            0xa2bfe8a1u,0xa81a664bu,0xc24b8b70u,0xc76c51a3u,
            0xd192e819u,0xd6990624u,0xf40e3585u,0x106aa070u,
            0x19a4c116u,0x1e376c08u,0x2748774cu,0x34b0bcb5u,
            0x391c0cb3u,0x4ed8aa4au,0x5b9cca4fu,0x682e6ff3u,
            0x748f82eeu,0x78a5636fu,0x84c87814u,0x8cc70208u,
            0x90befffau,0xa4506cebu,0xbef9a3f7u,0xc67178f2u
        };
        uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            w[i] = (static_cast<uint32_t>(p[i * 4]) << 24) |
                   (static_cast<uint32_t>(p[i * 4 + 1]) << 16) |
                   (static_cast<uint32_t>(p[i * 4 + 2]) << 8) |
                   static_cast<uint32_t>(p[i * 4 + 3]);
        }
        for (int i = 16; i < 64; ++i) {
            const uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            const uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = state[0], b = state[1], c = state[2], d = state[3];
        uint32_t e = state[4], f = state[5], g = state[6], h = state[7];
        for (int i = 0; i < 64; ++i) {
            const uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            const uint32_t ch = (e & f) ^ (~e & g);
            const uint32_t t1 = h + S1 + ch + K[i] + w[i];
            const uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t t2 = S0 + maj;
            h = g; g = f; f = e; e = d + t1;
            d = c; c = b; b = a; a = t1 + t2;
        }
        state[0] += a; state[1] += b; state[2] += c; state[3] += d;
        state[4] += e; state[5] += f; state[6] += g; state[7] += h;
    }

    void update(const uint8_t * data, size_t len) {
        if (data == nullptr || len == 0) return;
        total += static_cast<uint64_t>(len);
        while (len > 0) {
            const size_t need = 64 - buf_len;
            const size_t take = len < need ? len : need;
            std::memcpy(buf + buf_len, data, take);
            buf_len += take;
            data += take;
            len -= take;
            if (buf_len == 64) {
                block(buf);
                buf_len = 0;
            }
        }
    }

    void final(uint8_t out[32]) {
        const uint64_t bit_len = total * 8ULL;
        const uint8_t one = 0x80u;
        update(&one, 1);
        const uint8_t zero = 0x00u;
        while (buf_len != 56) update(&zero, 1);
        uint8_t len_be[8];
        for (int i = 0; i < 8; ++i) {
            len_be[i] = static_cast<uint8_t>((bit_len >> (56 - 8 * i)) & 0xFFu);
        }
        update(len_be, 8);
        for (int i = 0; i < 8; ++i) {
            out[i * 4] = static_cast<uint8_t>((state[i] >> 24) & 0xFFu);
            out[i * 4 + 1] = static_cast<uint8_t>((state[i] >> 16) & 0xFFu);
            out[i * 4 + 2] = static_cast<uint8_t>((state[i] >> 8) & 0xFFu);
            out[i * 4 + 3] = static_cast<uint8_t>(state[i] & 0xFFu);
        }
    }
};

void sha256_parts(const uint8_t * a, size_t alen,
                  const uint8_t * b, size_t blen,
                  uint8_t out[32]) {
    Sha256 s;
    s.init();
    s.update(a, alen);
    s.update(b, blen);
    s.final(out);
}

// ---------------------------------------------------------------------------
// Little-endian helpers and FNV-1a 64
// ---------------------------------------------------------------------------

void put_u32(std::vector<uint8_t> & b, uint32_t v) {
    for (int i = 0; i < 4; ++i) b.push_back(static_cast<uint8_t>((v >> (8 * i)) & 0xFFu));
}

void put_f32(std::vector<uint8_t> & b, float f) {
    uint32_t bits = 0;
    std::memcpy(&bits, &f, sizeof(bits));
    put_u32(b, bits);
}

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

uint16_t load_u16(const uint8_t * p) {
    return static_cast<uint16_t>(p[0]) |
           static_cast<uint16_t>(static_cast<uint16_t>(p[1]) << 8);
}

uint32_t load_u32(const uint8_t * p) {
    uint32_t v = 0;
    for (int i = 0; i < 4; ++i) v |= static_cast<uint32_t>(p[i]) << (8 * i);
    return v;
}

uint64_t load_u64(const uint8_t * p) {
    uint64_t v = 0;
    for (int i = 0; i < 8; ++i) v |= static_cast<uint64_t>(p[i]) << (8 * i);
    return v;
}

float load_f32(const uint8_t * p) {
    const uint32_t bits = load_u32(p);
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

uint64_t fnv1a_update(uint64_t h, const uint8_t * data, size_t len) {
    if (data == nullptr) return h;
    for (size_t i = 0; i < len; ++i) {
        h ^= static_cast<uint64_t>(data[i]);
        h *= kFnvPrime;
    }
    return h;
}

uint64_t header_checksum(const uint8_t * header, const uint8_t * payload, size_t plen) {
    uint64_t h = kFnvOffsetBasis;
    h = fnv1a_update(h, header, 64);
    h = fnv1a_update(h, payload, plen);
    return h;
}

// ---------------------------------------------------------------------------
// Math helpers
// ---------------------------------------------------------------------------

bool is_pow2_size(uint32_t n) {
    return n >= 1 && (n & (n - 1u)) == 0u;
}

void fwht_normalized(double * v, size_t n) {
    if (n < 2 || (n & (n - 1u)) != 0u) return;
    for (size_t len = 1; len < n; len <<= 1) {
        for (size_t i = 0; i < n; i += (len << 1)) {
            for (size_t j = 0; j < len; ++j) {
                const double a = v[i + j];
                const double b = v[i + j + len];
                v[i + j] = a + b;
                v[i + j + len] = a - b;
            }
        }
    }
    const double scale = 1.0 / std::sqrt(static_cast<double>(n));
    for (size_t i = 0; i < n; ++i) v[i] *= scale;
}

// Cyclic Jacobi eigensolver for a real symmetric n x n matrix (row-major).
// Returns descending eigenvalues and a row-major eigenvector matrix whose
// column c is eigenvector c. Deterministic; bounded by max_sweeps.
void jacobi_eigen_sorted(int n, std::vector<double> & a,
                         std::vector<double> & evec,
                         std::vector<double> & evals) {
    evec.assign(static_cast<size_t>(n) * static_cast<size_t>(n), 0.0);
    for (int i = 0; i < n; ++i) evec[static_cast<size_t>(i) * n + i] = 1.0;
    const int max_sweeps = 24;
    for (int sweep = 0; sweep < max_sweeps; ++sweep) {
        double off = 0.0;
        double diag = 0.0;
        for (int p = 0; p < n; ++p) {
            const double app = a[static_cast<size_t>(p) * n + p];
            diag += app * app;
            for (int q = p + 1; q < n; ++q) {
                const double apq = a[static_cast<size_t>(p) * n + q];
                off += apq * apq;
            }
        }
        if (off <= 1e-26 * (diag + 1e-300)) break;
        for (int p = 0; p < n; ++p) {
            for (int q = p + 1; q < n; ++q) {
                const double apq = a[static_cast<size_t>(p) * n + q];
                if (std::fabs(apq) <= 1e-300) continue;
                const double app = a[static_cast<size_t>(p) * n + p];
                const double aqq = a[static_cast<size_t>(q) * n + q];
                const double phi = 0.5 * std::atan2(2.0 * apq, app - aqq);
                const double c = std::cos(phi);
                const double s = std::sin(phi);
                for (int k = 0; k < n; ++k) {
                    if (k == p || k == q) continue;
                    const double akp = a[static_cast<size_t>(k) * n + p];
                    const double akq = a[static_cast<size_t>(k) * n + q];
                    const double np = c * akp + s * akq;
                    const double nq = -s * akp + c * akq;
                    a[static_cast<size_t>(k) * n + p] = np;
                    a[static_cast<size_t>(p) * n + k] = np;
                    a[static_cast<size_t>(k) * n + q] = nq;
                    a[static_cast<size_t>(q) * n + k] = nq;
                }
                a[static_cast<size_t>(p) * n + p] =
                        c * c * app + 2.0 * s * c * apq + s * s * aqq;
                a[static_cast<size_t>(q) * n + q] =
                        s * s * app - 2.0 * s * c * apq + c * c * aqq;
                a[static_cast<size_t>(p) * n + q] = 0.0;
                a[static_cast<size_t>(q) * n + p] = 0.0;
                for (int k = 0; k < n; ++k) {
                    const double vkp = evec[static_cast<size_t>(k) * n + p];
                    const double vkq = evec[static_cast<size_t>(k) * n + q];
                    evec[static_cast<size_t>(k) * n + p] = c * vkp + s * vkq;
                    evec[static_cast<size_t>(k) * n + q] = -s * vkp + c * vkq;
                }
            }
        }
    }
    evals.assign(static_cast<size_t>(n), 0.0);
    for (int i = 0; i < n; ++i) evals[static_cast<size_t>(i)] = a[static_cast<size_t>(i) * n + i];
    std::vector<int> order(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) order[static_cast<size_t>(i)] = i;
    std::stable_sort(order.begin(), order.end(), [&](int x, int y) {
        if (evals[static_cast<size_t>(x)] != evals[static_cast<size_t>(y)]) {
            return evals[static_cast<size_t>(x)] > evals[static_cast<size_t>(y)];
        }
        return x < y;
    });
    std::vector<double> sorted_vals(static_cast<size_t>(n));
    std::vector<double> sorted_vecs(static_cast<size_t>(n) * static_cast<size_t>(n));
    for (int c = 0; c < n; ++c) {
        const int src = order[static_cast<size_t>(c)];
        sorted_vals[static_cast<size_t>(c)] = evals[static_cast<size_t>(src)];
        for (int r = 0; r < n; ++r) {
            sorted_vecs[static_cast<size_t>(r) * n + c] =
                    evec[static_cast<size_t>(r) * n + src];
        }
    }
    evals.swap(sorted_vals);
    evec.swap(sorted_vecs);
}

uint64_t splitmix64_next(uint64_t & state) {
    state += 0x9E3779B97F4A7C15ULL;
    uint64_t z = state;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

std::vector<double> make_qjl_matrix(uint32_t m, uint32_t d, uint64_t seed) {
    std::vector<double> mat(static_cast<size_t>(m) * d);
    uint64_t state = seed;
    for (size_t i = 0; i < mat.size(); ++i) {
        const uint64_t r = splitmix64_next(state);
        mat[i] = (r & 1ULL) ? -1.0 : 1.0;
    }
    return mat;
}

// ---------------------------------------------------------------------------
// Wire header build / parse
// ---------------------------------------------------------------------------

struct HeaderFields {
    uint8_t  codec = kCodecHybrid;
    uint8_t  flags = 0;
    uint32_t tokens = 0;
    uint32_t dim = 0;
    uint32_t group_size = 0;
    uint32_t rank = 0;
    uint32_t qjl_m = 0;
    uint32_t group_count = 0;
    uint64_t raw_bytes = 0;
    uint64_t payload_bytes = 0;
    uint64_t total_residual_bits = 0;
    uint64_t seed = 0;
    uint8_t  raw_sha[32] = {};
};

std::vector<uint8_t> build_wire(const HeaderFields & h,
                                const uint8_t * payload, size_t payload_len) {
    std::vector<uint8_t> wire(kShardKvHeaderBytes, 0);
    uint8_t * hd = wire.data();
    std::memcpy(hd, kMagic, 4);
    store_u16(hd + 4, kWireVersion);
    hd[6] = h.codec;
    hd[7] = h.flags;
    store_u32(hd + 8, h.tokens);
    store_u32(hd + 12, h.dim);
    store_u32(hd + 16, h.group_size);
    store_u32(hd + 20, h.rank);
    store_u32(hd + 24, h.qjl_m);
    store_u32(hd + 28, h.group_count);
    store_u64(hd + 32, h.raw_bytes);
    store_u64(hd + 40, h.payload_bytes);
    store_u64(hd + 48, h.total_residual_bits);
    store_u64(hd + 56, h.seed);
    std::memcpy(hd + 72, h.raw_sha, 32);
    const uint64_t chk = header_checksum(hd, payload, payload_len);
    store_u64(hd + 64, chk);
    uint8_t wsha[32];
    sha256_parts(hd, 104, payload, payload_len, wsha);
    std::memcpy(hd + 104, wsha, 32);
    if (payload != nullptr && payload_len > 0) {
        wire.insert(wire.end(), payload, payload + payload_len);
    }
    return wire;
}

ShardKvStatus parse_header(const uint8_t * wire, size_t wire_len, HeaderFields & h) {
    if (wire == nullptr) return ShardKvStatus::InvalidArgument;
    if (wire_len < kShardKvHeaderBytes) return ShardKvStatus::TruncatedWire;
    if (std::memcmp(wire, kMagic, 4) != 0) return ShardKvStatus::BadMagic;
    if (load_u16(wire + 4) != kWireVersion) return ShardKvStatus::UnsupportedVersion;
    h.codec = wire[6];
    h.flags = wire[7];
    if (h.codec != kCodecHybrid && h.codec != kCodecRaw) return ShardKvStatus::MalformedPayload;
    if ((h.flags & static_cast<uint8_t>(~kKnownFlags)) != 0) return ShardKvStatus::MalformedPayload;
    h.tokens = load_u32(wire + 8);
    h.dim = load_u32(wire + 12);
    h.group_size = load_u32(wire + 16);
    h.rank = load_u32(wire + 20);
    h.qjl_m = load_u32(wire + 24);
    h.group_count = load_u32(wire + 28);
    h.raw_bytes = load_u64(wire + 32);
    h.payload_bytes = load_u64(wire + 40);
    h.total_residual_bits = load_u64(wire + 48);
    h.seed = load_u64(wire + 56);
    std::memcpy(h.raw_sha, wire + 72, 32);

    if (h.tokens == 0 || h.dim == 0) return ShardKvStatus::ShapeMismatch;
    if (h.tokens > kHardMaxTokens || h.dim > kHardMaxDim) return ShardKvStatus::ShapeMismatch;
    const uint64_t nelem = static_cast<uint64_t>(h.tokens) * h.dim;
    if (nelem > kHardMaxElements) return ShardKvStatus::SizeLimitExceeded;
    if (nelem > (std::numeric_limits<uint64_t>::max() / 4ULL)) return ShardKvStatus::OverflowGuard;
    if (h.raw_bytes != nelem * 4ULL) return ShardKvStatus::ShapeMismatch;

    const size_t payload_len = wire_len - kShardKvHeaderBytes;
    if (h.payload_bytes > static_cast<uint64_t>(payload_len)) return ShardKvStatus::TruncatedWire;
    if (h.payload_bytes < static_cast<uint64_t>(payload_len)) return ShardKvStatus::MalformedPayload;

    if (h.codec == kCodecRaw) {
        if (h.rank != 0 || h.qjl_m != 0 || h.group_count != 0 || h.group_size != 0 ||
            h.total_residual_bits != 0 || h.payload_bytes != h.raw_bytes) {
            return ShardKvStatus::MalformedPayload;
        }
        if ((h.flags & static_cast<uint8_t>(~kFlagFallback)) != 0) {
            return ShardKvStatus::MalformedPayload;
        }
    } else {
        if (h.group_size == 0 || h.group_size > kMaxGroupSize) return ShardKvStatus::MalformedPayload;
        const uint64_t expected_groups =
                (nelem + static_cast<uint64_t>(h.group_size) - 1ULL) / h.group_size;
        if (expected_groups > 0xFFFFFFFFULL || expected_groups != h.group_count) {
            return ShardKvStatus::MalformedPayload;
        }
        const uint32_t min_td = h.tokens < h.dim ? h.tokens : h.dim;
        if (h.rank > min_td || h.rank > kMaxRankHard) return ShardKvStatus::MalformedPayload;
        if (((h.flags & kFlagBase) != 0) != (h.rank > 0)) return ShardKvStatus::MalformedPayload;
        if (h.qjl_m > kMaxQjlProjections) return ShardKvStatus::MalformedPayload;
        if (((h.flags & kFlagQjl) != 0) != (h.qjl_m > 0)) return ShardKvStatus::MalformedPayload;
        if ((h.flags & kFlagRotated) &&
            !(h.dim >= 2 && is_pow2_size(h.dim))) return ShardKvStatus::MalformedPayload;
        if ((h.flags & kFlagResidualFwht) &&
            !(h.group_size >= 2 && is_pow2_size(h.group_size))) return ShardKvStatus::MalformedPayload;
    }

    const uint64_t chk = header_checksum(wire, wire + kShardKvHeaderBytes, payload_len);
    if (chk != load_u64(wire + 64)) return ShardKvStatus::ChecksumMismatch;
    uint8_t wsha[32];
    sha256_parts(wire, 104, wire + kShardKvHeaderBytes, payload_len, wsha);
    if (std::memcmp(wsha, wire + 104, 32) != 0) return ShardKvStatus::ChecksumMismatch;
    if (h.codec == kCodecRaw) {
        uint8_t rsha[32];
        sha256_parts(wire + kShardKvHeaderBytes, payload_len, nullptr, 0, rsha);
        if (std::memcmp(rsha, h.raw_sha, 32) != 0) return ShardKvStatus::ChecksumMismatch;
    }
    return ShardKvStatus::Ok;
}

// ---------------------------------------------------------------------------
// Decode implementation (validated parse -> floats)
// ---------------------------------------------------------------------------

struct DecodedWire {
    std::vector<float> values;
    HeaderFields header;
};

ShardKvStatus decode_impl(const uint8_t * wire, size_t wire_len, DecodedWire & out) {
    HeaderFields h;
    const ShardKvStatus ps = parse_header(wire, wire_len, h);
    if (ps != ShardKvStatus::Ok) return ps;
    const uint8_t * payload = wire + kShardKvHeaderBytes;
    const size_t plen = static_cast<size_t>(h.payload_bytes);
    const size_t nelem = static_cast<size_t>(h.tokens) * static_cast<size_t>(h.dim);
    out.header = h;
    out.values.clear();

    if (h.codec == kCodecRaw) {
        out.values.resize(nelem);
        for (size_t i = 0; i < nelem; ++i) {
            const float f = load_f32(payload + i * 4);
            if (!std::isfinite(f)) return ShardKvStatus::MalformedPayload;
            out.values[i] = f;
        }
        return ShardKvStatus::Ok;
    }

    size_t pos = 0;
    auto take = [&](size_t n) -> bool {
        if (n > plen - pos) return false;
        return true;
    };

    std::vector<float> means;
    std::vector<float> scales;
    if ((h.flags & kFlagChannelNorm) != 0) {
        const size_t need = static_cast<size_t>(h.dim) * 8;
        if (!take(need)) return ShardKvStatus::MalformedPayload;
        means.resize(h.dim);
        scales.resize(h.dim);
        for (uint32_t j = 0; j < h.dim; ++j) {
            means[j] = load_f32(payload + pos + static_cast<size_t>(j) * 4);
            scales[j] = load_f32(payload + pos + static_cast<size_t>(h.dim + j) * 4);
        }
        for (uint32_t j = 0; j < h.dim; ++j) {
            if (!std::isfinite(means[j]) || !std::isfinite(scales[j])) {
                return ShardKvStatus::MalformedPayload;
            }
        }
        pos += need;
    }

    std::vector<double> yhat(nelem, 0.0);
    if (h.rank > 0) {
        const uint64_t base_floats =
                static_cast<uint64_t>(h.rank) *
                (static_cast<uint64_t>(h.tokens) + static_cast<uint64_t>(h.dim));
        if (base_floats > kHardMaxElements * 2ULL) return ShardKvStatus::OverflowGuard;
        if (base_floats > (plen - pos) / 4ULL) return ShardKvStatus::MalformedPayload;
        const size_t u_count = static_cast<size_t>(h.tokens) * h.rank;
        const size_t v_count = static_cast<size_t>(h.dim) * h.rank;
        std::vector<float> u(u_count);
        std::vector<float> v(v_count);
        for (size_t i = 0; i < u_count; ++i) {
            u[i] = load_f32(payload + pos + i * 4);
            if (!std::isfinite(u[i])) return ShardKvStatus::MalformedPayload;
        }
        pos += u_count * 4;
        for (size_t i = 0; i < v_count; ++i) {
            v[i] = load_f32(payload + pos + i * 4);
            if (!std::isfinite(v[i])) return ShardKvStatus::MalformedPayload;
        }
        pos += v_count * 4;
        for (uint32_t t = 0; t < h.tokens; ++t) {
            for (uint32_t j = 0; j < h.dim; ++j) {
                double acc = 0.0;
                for (uint32_t k = 0; k < h.rank; ++k) {
                    acc += static_cast<double>(u[static_cast<size_t>(t) * h.rank + k]) *
                           static_cast<double>(v[static_cast<size_t>(j) * h.rank + k]);
                }
                yhat[static_cast<size_t>(t) * h.dim + j] = acc;
            }
        }
    }

    const uint32_t G = h.group_size;
    std::vector<double> group_vals;
    for (uint32_t g = 0; g < h.group_count; ++g) {
        const size_t start = static_cast<size_t>(g) * G;
        const size_t ng = std::min(static_cast<size_t>(G), nelem - start);
        if (!take(1)) return ShardKvStatus::MalformedPayload;
        const uint32_t bits = payload[pos];
        pos += 1;
        if (bits > kMaxGroupBits) return ShardKvStatus::MalformedPayload;
        float scale = 0.0f;
        if (bits > 0) {
            if (!take(4)) return ShardKvStatus::MalformedPayload;
            scale = load_f32(payload + pos);
            pos += 4;
            if (!std::isfinite(scale)) return ShardKvStatus::MalformedPayload;
        }
        const size_t code_bytes = (static_cast<size_t>(ng) * bits + 7u) / 8u;
        if (!take(code_bytes)) return ShardKvStatus::MalformedPayload;
        group_vals.assign(ng, 0.0);
        if (bits > 0) {
            const uint32_t levels = (1u << bits) - 1u;
            const double sd = static_cast<double>(scale);
            const uint8_t * cb = payload + pos;
            size_t bitpos = 0;
            for (size_t i = 0; i < ng; ++i) {
                uint32_t code = 0;
                for (uint32_t b = 0; b < bits; ++b) {
                    const uint8_t byte = cb[bitpos >> 3];
                    const uint32_t bit = (static_cast<uint32_t>(byte) >> (bitpos & 7u)) & 1u;
                    code |= bit << b;
                    ++bitpos;
                }
                if (code > levels) return ShardKvStatus::MalformedPayload;
                const double val = (2.0 * static_cast<double>(code) /
                                    static_cast<double>(levels) - 1.0) * sd;
                group_vals[i] = val;
            }
            pos += code_bytes;
        }
        if ((h.flags & kFlagResidualFwht) != 0 && ng == G && G >= 2) {
            fwht_normalized(group_vals.data(), ng);
        }
        for (size_t i = 0; i < ng; ++i) {
            yhat[start + i] += group_vals[i];
        }
    }

    if ((h.flags & kFlagQjl) != 0) {
        const size_t bits_bytes = (static_cast<size_t>(h.qjl_m) + 7u) / 8u;
        const size_t row_bytes = 4u + bits_bytes;
        const size_t sketch_bytes = static_cast<size_t>(h.tokens) * row_bytes;
        if (!take(sketch_bytes)) return ShardKvStatus::MalformedPayload;
        for (uint32_t t = 0; t < h.tokens; ++t) {
            const size_t off = pos + static_cast<size_t>(t) * row_bytes;
            const float norm = load_f32(payload + off);
            if (!std::isfinite(norm) || norm < 0.0f) return ShardKvStatus::MalformedPayload;
        }
        pos += sketch_bytes;
    }
    if (pos != plen) return ShardKvStatus::MalformedPayload;

    if ((h.flags & kFlagRotated) != 0) {
        for (uint32_t t = 0; t < h.tokens; ++t) {
            fwht_normalized(yhat.data() + static_cast<size_t>(t) * h.dim, h.dim);
        }
    }
    if ((h.flags & kFlagChannelNorm) != 0) {
        for (uint32_t t = 0; t < h.tokens; ++t) {
            for (uint32_t j = 0; j < h.dim; ++j) {
                const size_t idx = static_cast<size_t>(t) * h.dim + j;
                yhat[idx] = yhat[idx] * static_cast<double>(scales[j]) +
                            static_cast<double>(means[j]);
            }
        }
    }
    out.values.resize(nelem);
    for (size_t i = 0; i < nelem; ++i) {
        const float f = static_cast<float>(yhat[i]);
        if (!std::isfinite(f)) return ShardKvStatus::MalformedPayload;
        out.values[i] = f;
    }
    return ShardKvStatus::Ok;
}

// ---------------------------------------------------------------------------
// Encode helpers
// ---------------------------------------------------------------------------

bool finite_floats(const float * data, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        if (!std::isfinite(data[i])) return false;
    }
    return true;
}

void compute_raw_sha(const float * data, size_t n, uint8_t out[32]) {
    Sha256 s;
    s.init();
    for (size_t i = 0; i < n; ++i) {
        uint32_t bits = 0;
        std::memcpy(&bits, data + i, sizeof(bits));
        uint8_t b[4];
        for (int k = 0; k < 4; ++k) b[k] = static_cast<uint8_t>((bits >> (8 * k)) & 0xFFu);
        s.update(b, 4);
    }
    s.final(out);
}

void compute_errors(const float * orig, const std::vector<float> & rec,
                    double & rel, double & mae, double & max_abs) {
    double sum_err2 = 0.0;
    double sum_ref2 = 0.0;
    double sum_abs = 0.0;
    double mx = 0.0;
    for (size_t i = 0; i < rec.size(); ++i) {
        const double a = static_cast<double>(orig[i]);
        const double b = static_cast<double>(rec[i]);
        const double d = a - b;
        sum_err2 += d * d;
        sum_ref2 += a * a;
        const double ad = std::fabs(d);
        sum_abs += ad;
        if (ad > mx) mx = ad;
    }
    rel = std::sqrt(sum_err2) / std::max(std::sqrt(sum_ref2), 1e-30);
    mae = rec.empty() ? 0.0 : sum_abs / static_cast<double>(rec.size());
    max_abs = mx;
}

void fill_wire_stats_from_header(const HeaderFields & h, size_t wire_len,
                                 ShardKvStats & st) {
    st = ShardKvStats{};
    st.tokens = h.tokens;
    st.dim = h.dim;
    st.rank = h.rank;
    st.group_count = h.group_count;
    st.raw_bytes = h.raw_bytes;
    st.wire_bytes = static_cast<uint64_t>(wire_len);
    st.payload_bytes = h.payload_bytes;
    st.total_residual_bits = h.total_residual_bits;
    const uint64_t nelem = static_cast<uint64_t>(h.tokens) * h.dim;
    st.bits_per_element = nelem > 0 ? 8.0 * static_cast<double>(wire_len) /
                                            static_cast<double>(nelem) : 0.0;
    st.avg_residual_bits = nelem > 0 ? static_cast<double>(h.total_residual_bits) /
                                         static_cast<double>(nelem) : 0.0;
    st.compression_ratio = wire_len > 0 ? static_cast<double>(h.raw_bytes) /
                                              static_cast<double>(wire_len) : 1.0;
    st.rotated = (h.flags & kFlagRotated) != 0;
    st.residual_fwht = (h.flags & kFlagResidualFwht) != 0;
    st.channel_norm = (h.flags & kFlagChannelNorm) != 0;
    st.has_base = h.rank > 0;
    st.qjl_enabled = (h.flags & kFlagQjl) != 0;
    st.lossless = h.codec == kCodecRaw;
    st.fallback_used = (h.flags & kFlagFallback) != 0;
    if (h.rank > 0) {
        st.base_bytes = 4ULL * h.rank * (static_cast<uint64_t>(h.tokens) + h.dim);
    }
    if (st.lossless) {
        st.residual_bytes = 0;
        st.sketch_bytes = 0;
    } else {
        const uint64_t norm_bytes = st.channel_norm ? 8ULL * h.dim : 0ULL;
        const uint64_t sketch = st.qjl_enabled
                ? static_cast<uint64_t>(h.tokens) * (4ULL + (h.qjl_m + 7ULL) / 8ULL)
                : 0ULL;
        st.sketch_bytes = sketch;
        if (h.payload_bytes >= norm_bytes + st.base_bytes + sketch) {
            st.residual_bytes = h.payload_bytes - norm_bytes - st.base_bytes - sketch;
        }
    }
    st.status = ShardKvStatus::Ok;
}

std::vector<uint8_t> build_raw_wire(const float * data, uint32_t tokens,
                                    uint32_t dim, const uint8_t raw_sha[32],
                                    uint64_t seed, bool fallback) {
    const size_t nelem = static_cast<size_t>(tokens) * static_cast<size_t>(dim);
    HeaderFields h;
    h.codec = kCodecRaw;
    h.flags = fallback ? kFlagFallback : 0;
    h.tokens = tokens;
    h.dim = dim;
    h.group_size = 0;
    h.rank = 0;
    h.qjl_m = 0;
    h.group_count = 0;
    h.raw_bytes = static_cast<uint64_t>(nelem) * 4ULL;
    h.payload_bytes = h.raw_bytes;
    h.total_residual_bits = 0;
    h.seed = seed;
    std::memcpy(h.raw_sha, raw_sha, 32);
    std::vector<uint8_t> payload;
    payload.reserve(static_cast<size_t>(h.raw_bytes));
    for (size_t i = 0; i < nelem; ++i) put_f32(payload, data[i]);
    return build_wire(h, payload.data(), payload.size());
}

struct GroupCand {
    double pri;
    uint32_t idx;
};

struct GroupCandCmp {
    bool operator()(const GroupCand & a, const GroupCand & b) const {
        if (a.pri != b.pri) return a.pri < b.pri; // max-heap
        return a.idx > b.idx;                     // prefer lower index on tie
    }
};

void set_failure(ShardKvStats * stats, ShardKvStatus status) {
    if (stats != nullptr) {
        *stats = ShardKvStats{};
        stats->status = status;
    }
}

} // namespace

// ---------------------------------------------------------------------------
// Public status / config / API
// ---------------------------------------------------------------------------

const char * shard_kv_status_reason(ShardKvStatus status) noexcept {
    switch (status) {
        case ShardKvStatus::Ok: return "OK";
        case ShardKvStatus::InvalidArgument: return "NODATA:invalid-argument";
        case ShardKvStatus::ShapeMismatch: return "NODATA:shape-mismatch";
        case ShardKvStatus::NonFiniteInput: return "NODATA:nonfinite-input";
        case ShardKvStatus::InvalidConfig: return "NODATA:invalid-config";
        case ShardKvStatus::TruncatedWire: return "RED:truncated-wire";
        case ShardKvStatus::BadMagic: return "RED:bad-magic";
        case ShardKvStatus::UnsupportedVersion: return "RED:unsupported-version";
        case ShardKvStatus::ChecksumMismatch: return "RED:checksum-mismatch";
        case ShardKvStatus::MalformedPayload: return "RED:malformed-payload";
        case ShardKvStatus::ErrorBudgetUnsatisfiable: return "RED:error-budget-unsatisfiable";
        case ShardKvStatus::OverflowGuard: return "NODATA:overflow-guard";
        case ShardKvStatus::SizeLimitExceeded: return "NODATA:size-limit-exceeded";
    }
    return "NODATA:unknown-status";
}

const char * shard_kv_execution_class() noexcept {
    return "classical-cpu";
}

bool shard_kv_config_valid(const ShardKvConfig & cfg) noexcept {
    if (cfg.max_rank > kMaxRankHard) return false;
    if (!std::isfinite(cfg.rank_energy_tail) || cfg.rank_energy_tail < 0.0 ||
        cfg.rank_energy_tail > 1.0) return false;
    if (cfg.group_size == 0 || cfg.group_size > kMaxGroupSize) return false;
    if (!std::isfinite(cfg.target_residual_bits) || cfg.target_residual_bits < 0.0 ||
        cfg.target_residual_bits > 16.0) return false;
    if (cfg.min_group_bits > cfg.max_group_bits || cfg.max_group_bits > kMaxGroupBits) return false;
    if (cfg.residual_fwht) {
        if (cfg.group_size < 2 || !is_pow2_size(cfg.group_size)) return false;
    }
    if (cfg.qjl_projections > kMaxQjlProjections) return false;
    if (cfg.use_qjl && cfg.qjl_projections == 0) return false;
    if (!std::isfinite(cfg.max_rel_error) || cfg.max_rel_error < 0.0 ||
        cfg.max_rel_error > 1.0) return false;
    if (cfg.max_tokens == 0 || cfg.max_tokens > kHardMaxTokens) return false;
    if (cfg.max_dim == 0 || cfg.max_dim > kHardMaxDim) return false;
    if (cfg.max_elements == 0 || cfg.max_elements > kHardMaxElements) return false;
    return true;
}

ShardKvStatus shard_kv_encode(const float * data, uint32_t tokens, uint32_t dim,
                              const float * salience, const ShardKvConfig & cfg,
                              std::vector<uint8_t> & wire, ShardKvStats * stats) {
    wire.clear();
    set_failure(stats, ShardKvStatus::Ok);
    if (!shard_kv_config_valid(cfg)) {
        set_failure(stats, ShardKvStatus::InvalidConfig);
        return ShardKvStatus::InvalidConfig;
    }
    if (data == nullptr) {
        set_failure(stats, ShardKvStatus::InvalidArgument);
        return ShardKvStatus::InvalidArgument;
    }
    if (tokens == 0 || dim == 0) {
        set_failure(stats, ShardKvStatus::ShapeMismatch);
        return ShardKvStatus::ShapeMismatch;
    }
    if (tokens > cfg.max_tokens || dim > cfg.max_dim) {
        set_failure(stats, ShardKvStatus::SizeLimitExceeded);
        return ShardKvStatus::SizeLimitExceeded;
    }
    if (static_cast<uint64_t>(tokens) > (std::numeric_limits<uint64_t>::max() / dim)) {
        set_failure(stats, ShardKvStatus::OverflowGuard);
        return ShardKvStatus::OverflowGuard;
    }
    const uint64_t nelem64 = static_cast<uint64_t>(tokens) * dim;
    if (nelem64 > cfg.max_elements || nelem64 > kHardMaxElements) {
        set_failure(stats, ShardKvStatus::SizeLimitExceeded);
        return ShardKvStatus::SizeLimitExceeded;
    }
    if (nelem64 > (std::numeric_limits<size_t>::max() / sizeof(float))) {
        set_failure(stats, ShardKvStatus::OverflowGuard);
        return ShardKvStatus::OverflowGuard;
    }
    const size_t nelem = static_cast<size_t>(nelem64);
    if (!finite_floats(data, nelem)) {
        set_failure(stats, ShardKvStatus::NonFiniteInput);
        if (stats != nullptr) {
            stats->tokens = tokens;
            stats->dim = dim;
        }
        return ShardKvStatus::NonFiniteInput;
    }

    std::vector<double> sal_w(static_cast<size_t>(tokens), 1.0);
    if (salience != nullptr) {
        if (!finite_floats(salience, tokens)) {
            set_failure(stats, ShardKvStatus::NonFiniteInput);
            return ShardKvStatus::NonFiniteInput;
        }
        double sum = 0.0;
        for (uint32_t t = 0; t < tokens; ++t) {
            if (!(salience[t] > 0.0f)) {
                set_failure(stats, ShardKvStatus::InvalidArgument);
                return ShardKvStatus::InvalidArgument;
            }
            sal_w[t] = static_cast<double>(salience[t]);
            sum += sal_w[t];
        }
        if (!(sum > 0.0) || !std::isfinite(sum)) {
            set_failure(stats, ShardKvStatus::OverflowGuard);
            return ShardKvStatus::OverflowGuard;
        }
        const double mean = sum / static_cast<double>(tokens);
        for (uint32_t t = 0; t < tokens; ++t) sal_w[t] /= mean;
    }

    uint8_t raw_sha[32];
    compute_raw_sha(data, nelem, raw_sha);
    const uint64_t raw_bytes = nelem64 * 4ULL;

    // Exact forced-lossless lane.
    if (cfg.force_lossless) {
        wire = build_raw_wire(data, tokens, dim, raw_sha, cfg.seed, false);
        if (stats != nullptr) {
            set_failure(stats, ShardKvStatus::Ok);
            stats->tokens = tokens;
            stats->dim = dim;
            stats->raw_bytes = raw_bytes;
            stats->wire_bytes = wire.size();
            stats->payload_bytes = raw_bytes;
            stats->bits_per_element = 8.0 * static_cast<double>(wire.size()) /
                                      static_cast<double>(nelem);
            stats->compression_ratio = static_cast<double>(raw_bytes) /
                                       static_cast<double>(wire.size());
            stats->lossless = true;
            stats->status = ShardKvStatus::Ok;
        }
        return ShardKvStatus::Ok;
    }

    // S1: optional channel normalization, then row FWHT preconditioning.
    std::vector<double> y(nelem);
    std::vector<float> chan_means;
    std::vector<float> chan_scales;
    if (cfg.channel_norm) {
        chan_means.resize(dim);
        chan_scales.resize(dim);
        for (uint32_t j = 0; j < dim; ++j) {
            double mean = 0.0;
            for (uint32_t t = 0; t < tokens; ++t) {
                mean += static_cast<double>(data[static_cast<size_t>(t) * dim + j]);
            }
            mean /= static_cast<double>(tokens);
            double varsum = 0.0;
            for (uint32_t t = 0; t < tokens; ++t) {
                const double z = static_cast<double>(data[static_cast<size_t>(t) * dim + j]) - mean;
                varsum += z * z;
            }
            double rms = std::sqrt(varsum / static_cast<double>(tokens));
            if (!(rms > 1e-12) || !std::isfinite(rms)) rms = 1.0;
            chan_means[j] = static_cast<float>(mean);
            chan_scales[j] = static_cast<float>(rms);
            if (!std::isfinite(chan_means[j]) || !std::isfinite(chan_scales[j]) ||
                chan_scales[j] == 0.0f) {
                set_failure(stats, ShardKvStatus::OverflowGuard);
                return ShardKvStatus::OverflowGuard;
            }
        }
        for (uint32_t t = 0; t < tokens; ++t) {
            for (uint32_t j = 0; j < dim; ++j) {
                const size_t idx = static_cast<size_t>(t) * dim + j;
                y[idx] = (static_cast<double>(data[idx]) - static_cast<double>(chan_means[j])) /
                         static_cast<double>(chan_scales[j]);
            }
        }
    } else {
        for (size_t i = 0; i < nelem; ++i) y[i] = static_cast<double>(data[i]);
    }
    const bool rot_used = cfg.rotate && dim >= 2 && is_pow2_size(dim);
    if (rot_used) {
        for (uint32_t t = 0; t < tokens; ++t) {
            fwht_normalized(y.data() + static_cast<size_t>(t) * dim, dim);
        }
    }

    // S2: bounded-rank low-rank base on the smaller Gram matrix.
    uint32_t rank = 0;
    std::vector<float> u_f, v_f;
    const uint32_t min_td = tokens < dim ? tokens : dim;
    if (cfg.max_rank > 0 && min_td > 0 && min_td <= kMaxJacobiDim) {
        const uint32_t gram_n = min_td;
        std::vector<double> gram(static_cast<size_t>(gram_n) * gram_n, 0.0);
        if (tokens >= dim) {
            for (uint32_t t = 0; t < tokens; ++t) {
                const double * row = y.data() + static_cast<size_t>(t) * dim;
                for (uint32_t i = 0; i < dim; ++i) {
                    for (uint32_t j = i; j < dim; ++j) {
                        gram[static_cast<size_t>(i) * dim + j] += row[i] * row[j];
                    }
                }
            }
            for (uint32_t i = 0; i < dim; ++i) {
                for (uint32_t j = 0; j < i; ++j) {
                    gram[static_cast<size_t>(i) * dim + j] =
                            gram[static_cast<size_t>(j) * dim + i];
                }
            }
        } else {
            for (uint32_t t = 0; t < tokens; ++t) {
                const double * row_t = y.data() + static_cast<size_t>(t) * dim;
                for (uint32_t s = t; s < tokens; ++s) {
                    const double * row_s = y.data() + static_cast<size_t>(s) * dim;
                    double dot = 0.0;
                    for (uint32_t j = 0; j < dim; ++j) dot += row_t[j] * row_s[j];
                    gram[static_cast<size_t>(t) * tokens + s] = dot;
                    gram[static_cast<size_t>(s) * tokens + t] = dot;
                }
            }
        }
        std::vector<double> evec, evals;
        jacobi_eigen_sorted(static_cast<int>(gram_n), gram, evec, evals);
        double total_energy = 0.0;
        for (uint32_t i = 0; i < gram_n; ++i) {
            if (evals[i] > 0.0) total_energy += evals[i];
        }
        if (total_energy > 1e-300) {
            const uint32_t rmax = std::min(cfg.max_rank, min_td);
            uint32_t chosen = 0;
            for (uint32_t r = 1; r <= rmax; ++r) {
                double tail = 0.0;
                for (uint32_t i = r; i < gram_n; ++i) {
                    if (evals[i] > 0.0) tail += evals[i];
                }
                if (tail / total_energy <= cfg.rank_energy_tail + 1e-15) {
                    chosen = r;
                    break;
                }
            }
            const uint64_t base_bytes_candidate = 4ULL * chosen *
                    (static_cast<uint64_t>(tokens) + dim);
            if (chosen > 0 && base_bytes_candidate < raw_bytes) {
                rank = chosen;
                u_f.assign(static_cast<size_t>(tokens) * rank, 0.0f);
                v_f.assign(static_cast<size_t>(dim) * rank, 0.0f);
                if (tokens >= dim) {
                    for (uint32_t j = 0; j < dim; ++j) {
                        for (uint32_t k = 0; k < rank; ++k) {
                            v_f[static_cast<size_t>(j) * rank + k] =
                                    static_cast<float>(evec[static_cast<size_t>(j) * dim + k]);
                        }
                    }
                    for (uint32_t t = 0; t < tokens; ++t) {
                        const double * row = y.data() + static_cast<size_t>(t) * dim;
                        for (uint32_t k = 0; k < rank; ++k) {
                            double acc = 0.0;
                            for (uint32_t j = 0; j < dim; ++j) {
                                acc += row[j] * evec[static_cast<size_t>(j) * dim + k];
                            }
                            u_f[static_cast<size_t>(t) * rank + k] = static_cast<float>(acc);
                        }
                    }
                } else {
                    for (uint32_t t = 0; t < tokens; ++t) {
                        for (uint32_t k = 0; k < rank; ++k) {
                            u_f[static_cast<size_t>(t) * rank + k] =
                                    static_cast<float>(evec[static_cast<size_t>(t) * tokens + k]);
                        }
                    }
                    for (uint32_t j = 0; j < dim; ++j) {
                        for (uint32_t k = 0; k < rank; ++k) {
                            double acc = 0.0;
                            for (uint32_t t = 0; t < tokens; ++t) {
                                acc += y[static_cast<size_t>(t) * dim + j] *
                                       evec[static_cast<size_t>(t) * tokens + k];
                            }
                            v_f[static_cast<size_t>(j) * rank + k] = static_cast<float>(acc);
                        }
                    }
                }
                for (size_t i = 0; i < u_f.size(); ++i) {
                    if (!std::isfinite(u_f[i])) { rank = 0; break; }
                }
                if (rank > 0) {
                    for (size_t i = 0; i < v_f.size(); ++i) {
                        if (!std::isfinite(v_f[i])) { rank = 0; break; }
                    }
                }
                if (rank == 0) {
                    u_f.clear();
                    v_f.clear();
                }
            }
        }
    }

    // Residual R = Y - base(as decoded from stored float32 cores).
    std::vector<double> residual(nelem);
    if (rank == 0) {
        residual = y;
    } else {
        for (uint32_t t = 0; t < tokens; ++t) {
            for (uint32_t j = 0; j < dim; ++j) {
                double base = 0.0;
                for (uint32_t k = 0; k < rank; ++k) {
                    base += static_cast<double>(u_f[static_cast<size_t>(t) * rank + k]) *
                            static_cast<double>(v_f[static_cast<size_t>(j) * rank + k]);
                }
                const size_t idx = static_cast<size_t>(t) * dim + j;
                residual[idx] = y[idx] - base;
            }
        }
    }

    // S3/S4: residual group FWHT + water-filled bit allocation.
    const uint32_t G = cfg.group_size;
    const size_t group_count = (nelem + G - 1u) / G;
    const bool group_fwht_used = cfg.residual_fwht && G >= 2 && is_pow2_size(G) &&
                                 nelem >= G;
    std::vector<double> rwork = residual;
    std::vector<float> scales(group_count, 0.0f);
    std::vector<float> meanabs_f(group_count, 0.0f);
    std::vector<double> cg(group_count, 0.0);
    for (size_t g = 0; g < group_count; ++g) {
        const size_t start = g * G;
        const size_t ng = std::min(static_cast<size_t>(G), nelem - start);
        if (group_fwht_used && ng == G) {
            fwht_normalized(rwork.data() + start, ng);
        }
        double maxabs = 0.0;
        double sumabs = 0.0;
        double w_sum = 0.0;
        for (size_t i = 0; i < ng; ++i) {
            const double a = std::fabs(rwork[start + i]);
            if (a > maxabs) maxabs = a;
            sumabs += a;
            const size_t idx = start + i;
            const uint32_t t = static_cast<uint32_t>(idx / dim);
            w_sum += sal_w[t];
        }
        const float sf = static_cast<float>(maxabs);
        scales[g] = std::isfinite(sf) ? sf : 0.0f;
        const double meanabs = ng > 0 ? sumabs / static_cast<double>(ng) : 0.0;
        const float mf = static_cast<float>(meanabs);
        meanabs_f[g] = std::isfinite(mf) ? mf : 0.0f;
        const double sd = static_cast<double>(scales[g]);
        const double wg = ng > 0 ? w_sum / static_cast<double>(ng) : 1.0;
        cg[g] = wg * sd * sd;
    }

    std::vector<uint8_t> bits(group_count, cfg.min_group_bits);
    uint64_t total_bits = static_cast<uint64_t>(cfg.min_group_bits) * nelem64;
    uint64_t budget = static_cast<uint64_t>(
            std::floor(cfg.target_residual_bits * static_cast<double>(nelem) + 1e-9));
    const uint64_t min_budget = static_cast<uint64_t>(cfg.min_group_bits) * nelem64;
    const uint64_t max_budget = static_cast<uint64_t>(cfg.max_group_bits) * nelem64;
    if (budget < min_budget) budget = min_budget;
    if (budget > max_budget) budget = max_budget;

    std::priority_queue<GroupCand, std::vector<GroupCand>, GroupCandCmp> pq;
    for (size_t g = 0; g < group_count; ++g) {
        if (bits[g] < cfg.max_group_bits && cg[g] > 0.0) {
            const double pri = std::ldexp(cg[g], -2 * static_cast<int>(bits[g]));
            if (pri > 0.0) pq.push(GroupCand{pri, static_cast<uint32_t>(g)});
        }
    }
    while (total_bits < budget && !pq.empty()) {
        const GroupCand top = pq.top();
        pq.pop();
        const size_t g = top.idx;
        const size_t start = g * G;
        const size_t ng = std::min(static_cast<size_t>(G), nelem - start);
        if (bits[g] >= cfg.max_group_bits) continue;
        if (static_cast<uint64_t>(ng) > budget - total_bits) break;
        bits[g] = static_cast<uint8_t>(bits[g] + 1u);
        total_bits += ng;
        if (bits[g] < cfg.max_group_bits && cg[g] > 0.0) {
            const double pri = std::ldexp(cg[g], -2 * static_cast<int>(bits[g]));
            if (pri > 0.0) pq.push(GroupCand{pri, static_cast<uint32_t>(g)});
        }
    }

    // S0 payload prefix: channel norm + base cores.
    std::vector<uint8_t> payload;
    payload.reserve(nelem + 1024);
    if (cfg.channel_norm) {
        for (uint32_t j = 0; j < dim; ++j) put_f32(payload, chan_means[j]);
        for (uint32_t j = 0; j < dim; ++j) put_f32(payload, chan_scales[j]);
    }
    if (rank > 0) {
        for (size_t i = 0; i < u_f.size(); ++i) put_f32(payload, u_f[i]);
        for (size_t i = 0; i < v_f.size(); ++i) put_f32(payload, v_f[i]);
    }
    const size_t payload_prefix_bytes = payload.size();

    uint32_t min_used = 255, max_used = 0;
    for (size_t g = 0; g < group_count; ++g) {
        const size_t start = g * G;
        const size_t ng = std::min(static_cast<size_t>(G), nelem - start);
        const uint32_t b = bits[g];
        if (b < min_used) min_used = b;
        if (b > max_used) max_used = b;
        payload.push_back(static_cast<uint8_t>(b));
        if (b == 0) continue;
        // 1-bit optimal symmetric levels are at +/- mean|x| (not max), which
        // keeps distortion monotonically below the zero-bit residual.
        const float sf = (b == 1) ? meanabs_f[g] : scales[g];
        put_f32(payload, sf);
        const double sd = static_cast<double>(sf);
        const uint32_t levels = (1u << b) - 1u;
        const size_t code_bytes = (static_cast<size_t>(ng) * b + 7u) / 8u;
        std::vector<uint8_t> packed(code_bytes, 0);
        size_t bitpos = 0;
        for (size_t i = 0; i < ng; ++i) {
            const double x = rwork[start + i];
            uint32_t code = 0;
            if (sd > 0.0) {
                const double yq = (x / sd + 1.0) * 0.5 * static_cast<double>(levels);
                const long long ci = std::llround(yq);
                if (ci <= 0) code = 0;
                else if (ci >= static_cast<long long>(levels)) code = levels;
                else code = static_cast<uint32_t>(ci);
            }
            for (uint32_t k = 0; k < b; ++k) {
                const uint32_t bit = (code >> k) & 1u;
                if (bit != 0) packed[bitpos >> 3] |= static_cast<uint8_t>(1u << (bitpos & 7u));
                ++bitpos;
            }
        }
        payload.insert(payload.end(), packed.begin(), packed.end());
    }
    if (group_count == 0) { min_used = 0; max_used = 0; }
    const size_t residual_bytes = payload.size() - payload_prefix_bytes;

    HeaderFields hf;
    hf.codec = kCodecHybrid;
    hf.flags = (rot_used ? kFlagRotated : 0) |
               (cfg.channel_norm ? kFlagChannelNorm : 0) |
               (rank > 0 ? kFlagBase : 0) |
               (group_fwht_used ? kFlagResidualFwht : 0);
    hf.tokens = tokens;
    hf.dim = dim;
    hf.group_size = G;
    hf.rank = rank;
    hf.qjl_m = 0;
    hf.group_count = static_cast<uint32_t>(group_count);
    hf.raw_bytes = raw_bytes;
    hf.payload_bytes = payload.size();
    hf.total_residual_bits = total_bits;
    hf.seed = cfg.seed;
    std::memcpy(hf.raw_sha, raw_sha, 32);

    // Build temporary hybrid wire (without QJL) to get the exact decoded floats.
    std::vector<uint8_t> temp_wire = build_wire(hf, payload.data(), payload.size());
    DecodedWire tmp_dec;
    const ShardKvStatus tmp_status =
            decode_impl(temp_wire.data(), temp_wire.size(), tmp_dec);
    if (tmp_status != ShardKvStatus::Ok) {
        set_failure(stats, tmp_status);
        return tmp_status;
    }

    // Optional QJL-like 1-bit residual sketch over the original-domain error.
    uint64_t sketch_bytes = 0;
    if (cfg.use_qjl) {
        const uint32_t m = cfg.qjl_projections;
        const size_t bits_bytes = (static_cast<size_t>(m) + 7u) / 8u;
        const size_t row_bytes = 4u + bits_bytes;
        const std::vector<double> smat = make_qjl_matrix(m, dim, cfg.seed);
        std::vector<uint8_t> sketch;
        sketch.reserve(static_cast<size_t>(tokens) * row_bytes);
        for (uint32_t t = 0; t < tokens; ++t) {
            std::vector<double> err(static_cast<size_t>(dim));
            double n2 = 0.0;
            for (uint32_t j = 0; j < dim; ++j) {
                const size_t idx = static_cast<size_t>(t) * dim + j;
                const double e = static_cast<double>(data[idx]) -
                                 static_cast<double>(tmp_dec.values[idx]);
                err[j] = e;
                n2 += e * e;
            }
            const float nf = static_cast<float>(std::sqrt(n2));
            put_f32(sketch, nf);
            std::vector<uint8_t> sb(bits_bytes, 0);
            for (uint32_t i = 0; i < m; ++i) {
                double dot = 0.0;
                const double * srow = smat.data() + static_cast<size_t>(i) * dim;
                for (uint32_t j = 0; j < dim; ++j) dot += srow[j] * err[j];
                if (dot >= 0.0) sb[i >> 3] |= static_cast<uint8_t>(1u << (i & 7u));
            }
            sketch.insert(sketch.end(), sb.begin(), sb.end());
        }
        sketch_bytes = sketch.size();
        payload.insert(payload.end(), sketch.begin(), sketch.end());
        hf.flags |= kFlagQjl;
        hf.qjl_m = m;
        hf.payload_bytes = payload.size();
    }

    wire = build_wire(hf, payload.data(), payload.size());
    DecodedWire final_dec;
    const ShardKvStatus dec_status = decode_impl(wire.data(), wire.size(), final_dec);
    if (dec_status != ShardKvStatus::Ok) {
        wire.clear();
        set_failure(stats, dec_status);
        return dec_status;
    }
    double rel = 0.0, mae = 0.0, max_abs = 0.0;
    compute_errors(data, final_dec.values, rel, mae, max_abs);

    const uint64_t raw_wire_bytes = kShardKvHeaderBytes + raw_bytes;
    const bool needs_fallback = (rel > cfg.max_rel_error) ||
                                (static_cast<uint64_t>(wire.size()) >= raw_wire_bytes);
    if (needs_fallback) {
        if (!cfg.allow_lossless_fallback) {
            wire.clear();
            set_failure(stats, ShardKvStatus::ErrorBudgetUnsatisfiable);
            if (stats != nullptr) {
                stats->tokens = tokens;
                stats->dim = dim;
            }
            return ShardKvStatus::ErrorBudgetUnsatisfiable;
        }
        wire = build_raw_wire(data, tokens, dim, raw_sha, cfg.seed, true);
        if (stats != nullptr) {
            set_failure(stats, ShardKvStatus::Ok);
            stats->tokens = tokens;
            stats->dim = dim;
            stats->raw_bytes = raw_bytes;
            stats->wire_bytes = wire.size();
            stats->payload_bytes = raw_bytes;
            stats->bits_per_element = 8.0 * static_cast<double>(wire.size()) /
                                      static_cast<double>(nelem);
            stats->compression_ratio = static_cast<double>(raw_bytes) /
                                       static_cast<double>(wire.size());
            stats->lossless = true;
            stats->fallback_used = true;
            stats->status = ShardKvStatus::Ok;
        }
        return ShardKvStatus::Ok;
    }

    if (stats != nullptr) {
        fill_wire_stats_from_header(hf, wire.size(), *stats);
        stats->min_group_bits_used = min_used;
        stats->max_group_bits_used = max_used;
        stats->rel_frobenius_error = rel;
        stats->mae = mae;
        stats->max_abs_error = max_abs;
        stats->base_bytes = rank > 0
                ? 4ULL * rank * (static_cast<uint64_t>(tokens) + dim) : 0ULL;
        stats->residual_bytes = residual_bytes;
        stats->sketch_bytes = sketch_bytes;
        stats->status = ShardKvStatus::Ok;
    }
    return ShardKvStatus::Ok;
}

ShardKvStatus shard_kv_decode(const uint8_t * wire, size_t wire_len,
                              std::vector<float> & out,
                              uint32_t * out_tokens, uint32_t * out_dim,
                              ShardKvStats * stats) {
    out.clear();
    DecodedWire dec;
    const ShardKvStatus st = decode_impl(wire, wire_len, dec);
    if (st != ShardKvStatus::Ok) {
        set_failure(stats, st);
        return st;
    }
    out = std::move(dec.values);
    if (out_tokens != nullptr) *out_tokens = dec.header.tokens;
    if (out_dim != nullptr) *out_dim = dec.header.dim;
    if (stats != nullptr) {
        fill_wire_stats_from_header(dec.header, wire_len, *stats);
        // Decode has no reference block, so reconstruction error is unmeasured.
        stats->rel_frobenius_error = 0.0;
        stats->mae = 0.0;
        stats->max_abs_error = 0.0;
        stats->min_group_bits_used = 0;
        stats->max_group_bits_used = 0;
    }
    return ShardKvStatus::Ok;
}

ShardKvStatus shard_kv_query_dot(const uint8_t * wire, size_t wire_len,
                                 uint32_t token, const float * query,
                                 double * out_dot, bool * out_used_qjl) {
    if (out_dot == nullptr || query == nullptr) return ShardKvStatus::InvalidArgument;
    DecodedWire dec;
    const ShardKvStatus ds = decode_impl(wire, wire_len, dec);
    if (ds != ShardKvStatus::Ok) return ds;
    const HeaderFields & h = dec.header;
    if (token >= h.tokens) return ShardKvStatus::InvalidArgument;
    if (!finite_floats(query, h.dim)) return ShardKvStatus::NonFiniteInput;
    double dot = 0.0;
    for (uint32_t j = 0; j < h.dim; ++j) {
        dot += static_cast<double>(query[j]) *
               static_cast<double>(dec.values[static_cast<size_t>(token) * h.dim + j]);
    }
    bool used = false;
    if ((h.flags & kFlagQjl) != 0 && h.qjl_m > 0) {
        const uint8_t * payload = wire + kShardKvHeaderBytes;
        const size_t plen = static_cast<size_t>(h.payload_bytes);
        size_t pos = 0;
        if ((h.flags & kFlagChannelNorm) != 0) pos += static_cast<size_t>(h.dim) * 8u;
        if (h.rank > 0) {
            pos += 4u * static_cast<size_t>(h.rank) *
                   (static_cast<size_t>(h.tokens) + h.dim);
        }
        for (uint32_t g = 0; g < h.group_count; ++g) {
            const size_t start = static_cast<size_t>(g) * h.group_size;
            const size_t nelem = static_cast<size_t>(h.tokens) * h.dim;
            const size_t ng = std::min(static_cast<size_t>(h.group_size), nelem - start);
            if (pos >= plen) return ShardKvStatus::MalformedPayload;
            const uint32_t bits = payload[pos++];
            if (bits > 0) {
                pos += 4u;
                pos += (ng * bits + 7u) / 8u;
            }
            if (pos > plen) return ShardKvStatus::MalformedPayload;
        }
        const size_t bits_bytes = (static_cast<size_t>(h.qjl_m) + 7u) / 8u;
        const size_t row_bytes = 4u + bits_bytes;
        if (pos > plen || static_cast<size_t>(h.tokens) * row_bytes > plen - pos) {
            return ShardKvStatus::MalformedPayload;
        }
        const size_t off = pos + static_cast<size_t>(token) * row_bytes;
        const double norm = static_cast<double>(load_f32(payload + off));
        const uint8_t * sb = payload + off + 4u;
        std::vector<double> smat = make_qjl_matrix(h.qjl_m, h.dim, h.seed);
        double corr = 0.0;
        for (uint32_t i = 0; i < h.qjl_m; ++i) {
            const double * srow = smat.data() + static_cast<size_t>(i) * h.dim;
            double sq = 0.0;
            for (uint32_t j = 0; j < h.dim; ++j) sq += srow[j] * static_cast<double>(query[j]);
            const bool positive = ((sb[i >> 3] >> (i & 7u)) & 1u) != 0;
            corr += (positive ? sq : -sq);
        }
        const double scale = norm * std::sqrt(1.57079632679489661923) /
                             static_cast<double>(h.qjl_m);
        dot += scale * corr;
        used = true;
    }
    *out_dot = dot;
    if (out_used_qjl != nullptr) *out_used_qjl = used;
    return ShardKvStatus::Ok;
}

// ---------------------------------------------------------------------------
// Receipt / digest
// ---------------------------------------------------------------------------

void shard_kv_sha256(const uint8_t * data, size_t len, uint8_t out[32]) {
    sha256_parts(data, len, nullptr, 0, out);
}

ShardKvReceipt shard_kv_receipt(const std::vector<uint8_t> & wire,
                                const ShardKvStats & stats) {
    ShardKvReceipt r;
    r.tokens = stats.tokens;
    r.dim = stats.dim;
    r.rank = stats.rank;
    r.raw_bytes = stats.raw_bytes;
    r.wire_bytes = wire.size();
    r.base_bytes = stats.base_bytes;
    r.residual_bytes = stats.residual_bytes;
    r.sketch_bytes = stats.sketch_bytes;
    r.bits_per_element = stats.bits_per_element;
    r.rel_frobenius_error = stats.rel_frobenius_error;
    r.rotated = stats.rotated;
    r.residual_fwht = stats.residual_fwht;
    r.lossless = stats.lossless;
    r.fallback_used = stats.fallback_used;
    r.qjl_enabled = stats.qjl_enabled;
    if (wire.size() >= 104 && std::memcmp(wire.data(), kMagic, 4) == 0) {
        std::memcpy(r.raw_digest, wire.data() + 72, 32);
    }
    shard_kv_sha256(wire.data(), wire.size(), r.wire_digest);
    return r;
}

std::string shard_kv_digest_hex(const uint8_t digest[32]) {
    static const char * hex = "0123456789abcdef";
    std::string s(64, '0');
    for (int i = 0; i < 32; ++i) {
        s[static_cast<size_t>(i) * 2] = hex[(digest[i] >> 4) & 0x0Fu];
        s[static_cast<size_t>(i) * 2 + 1] = hex[digest[i] & 0x0Fu];
    }
    return s;
}

std::string shard_kv_receipt_canonical(const ShardKvReceipt & receipt) {
    std::ostringstream oss;
    oss.imbue(std::locale::classic());
    oss << "shard-kv-receipt/v1"
        << " tokens=" << receipt.tokens
        << " dim=" << receipt.dim
        << " rank=" << receipt.rank
        << " raw_bytes=" << receipt.raw_bytes
        << " wire_bytes=" << receipt.wire_bytes
        << " base_bytes=" << receipt.base_bytes
        << " residual_bytes=" << receipt.residual_bytes
        << " sketch_bytes=" << receipt.sketch_bytes
        << " bpe=" << std::setprecision(12) << receipt.bits_per_element
        << " rel_err=" << std::setprecision(12) << receipt.rel_frobenius_error
        << " rotated=" << (receipt.rotated ? 1 : 0)
        << " residual_fwht=" << (receipt.residual_fwht ? 1 : 0)
        << " lossless=" << (receipt.lossless ? 1 : 0)
        << " fallback=" << (receipt.fallback_used ? 1 : 0)
        << " qjl=" << (receipt.qjl_enabled ? 1 : 0)
        << " raw_sha256=" << shard_kv_digest_hex(receipt.raw_digest)
        << " wire_sha256=" << shard_kv_digest_hex(receipt.wire_digest);
    return oss.str();
}

} // namespace shardkv
} // namespace cyber_llama
