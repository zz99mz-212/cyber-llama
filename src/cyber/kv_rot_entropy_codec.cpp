// Clean-room deterministic classical CPU KV row/matrix codec.
// Standard C++17 library only. No quantum/GPU/accelerator claim.

#include "cyber_llama/kv_rot_entropy_codec.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <cstdio>
#include <limits>
#include <queue>
#include <utility>

namespace cyber_llama {
namespace kvrotent {

namespace {

constexpr uint8_t kMagic[4] = {'K', 'V', 'R', 'E'};
constexpr uint8_t kFlagRotate        = 1u << 0;
constexpr uint8_t kFlagAsymmetric    = 1u << 1;
constexpr uint8_t kFlagAdaptive      = 1u << 2;
constexpr uint8_t kFlagLosslessRaw   = 1u << 3;
constexpr uint8_t kFlagEntropy       = 1u << 4;
constexpr uint8_t kFlagOutlier       = 1u << 5;
constexpr uint8_t kFlagScaleLog8     = 1u << 6;
constexpr uint8_t kFlagRowRawAllowed = 1u << 7;

constexpr uint8_t kRowRaw          = 1u << 0;
constexpr uint8_t kRowEntropy      = 1u << 1;
constexpr uint8_t kRowOutlier      = 1u << 2;

constexpr uint64_t kFnvOffset = 14695981039346656037ULL;
constexpr uint64_t kFnvPrime  = 1099511628211ULL;

inline bool is_pow2(uint32_t x) { return x >= 1u && (x & (x - 1u)) == 0u; }

inline void put_u16(std::vector<uint8_t> & v, uint16_t x) {
    v.push_back(static_cast<uint8_t>(x & 0xffu));
    v.push_back(static_cast<uint8_t>((x >> 8) & 0xffu));
}
inline void put_u32(std::vector<uint8_t> & v, uint32_t x) {
    for (int i = 0; i < 4; ++i) v.push_back(static_cast<uint8_t>((x >> (8 * i)) & 0xffu));
}
inline void put_u64(std::vector<uint8_t> & v, uint64_t x) {
    for (int i = 0; i < 8; ++i) v.push_back(static_cast<uint8_t>((x >> (8 * i)) & 0xffu));
}
inline void put_f32(std::vector<uint8_t> & v, float f) {
    uint32_t b = 0;
    std::memcpy(&b, &f, 4);
    put_u32(v, b);
}
inline uint16_t get_u16(const uint8_t * p) {
    return static_cast<uint16_t>(uint16_t(p[0]) | (uint16_t(p[1]) << 8));
}
inline uint32_t get_u32(const uint8_t * p) {
    return uint32_t(p[0]) | (uint32_t(p[1]) << 8) | (uint32_t(p[2]) << 16) | (uint32_t(p[3]) << 24);
}
inline uint64_t get_u64(const uint8_t * p) {
    uint64_t v = 0;
    for (int i = 0; i < 8; ++i) v |= uint64_t(p[i]) << (8 * i);
    return v;
}
inline float get_f32(const uint8_t * p) {
    const uint32_t b = get_u32(p);
    float f = 0.0f;
    std::memcpy(&f, &b, 4);
    return f;
}
inline void write_u16(uint8_t * p, uint16_t x) {
    p[0] = static_cast<uint8_t>(x & 0xffu);
    p[1] = static_cast<uint8_t>((x >> 8) & 0xffu);
}
inline void write_u32(uint8_t * p, uint32_t x) {
    for (int i = 0; i < 4; ++i) p[i] = static_cast<uint8_t>((x >> (8 * i)) & 0xffu);
}
inline void write_u64(uint8_t * p, uint64_t x) {
    for (int i = 0; i < 8; ++i) p[i] = static_cast<uint8_t>((x >> (8 * i)) & 0xffu);
}

// --- binary16 helpers (round-to-nearest-even, finite validation) -------------

uint16_t f32_to_f16_bits(float f) {
    uint32_t x = 0;
    std::memcpy(&x, &f, 4);
    const uint16_t sign = static_cast<uint16_t>((x >> 16) & 0x8000u);
    const uint32_t a = x & 0x7fffffffu;
    if (a >= 0x7f800000u) return static_cast<uint16_t>(sign | 0x7c00u);
    if (a > 0x477fe000u) return static_cast<uint16_t>(sign | 0x7c00u); // overflow -> inf
    if (a < 0x33000000u) return sign; // rounds to signed zero
    const int32_t exp = static_cast<int32_t>((a >> 23) & 0xffu) - 127;
    const uint32_t mant = a & 0x7fffffu;
    if (exp >= -14) {
        uint32_t he = static_cast<uint32_t>(exp + 15);
        uint32_t hm = mant >> 13;
        const uint32_t rem = mant & 0x1fffu;
        if (rem > 0x1000u || (rem == 0x1000u && (hm & 1u) != 0u)) {
            ++hm;
            if (hm == 0x400u) { hm = 0u; ++he; }
        }
        if (he >= 31u) return static_cast<uint16_t>(sign | 0x7c00u);
        return static_cast<uint16_t>(sign | (he << 10) | hm);
    }
    const int rshift = -exp - 1; // exp <= -15 -> rshift >= 14
    if (rshift >= 32) return sign;
    const uint32_t full = mant | 0x800000u;
    uint32_t q = full >> rshift;
    const uint32_t mask = (rshift == 32) ? 0xffffffffu : ((1u << rshift) - 1u);
    const uint32_t rem = full & mask;
    const uint32_t half = 1u << (rshift - 1);
    if (rem > half || (rem == half && (q & 1u) != 0u)) ++q;
    if (q == 0u) return sign;
    return static_cast<uint16_t>(sign | q);
}

double f16_bits_to_double(uint16_t h) {
    const uint32_t sign = (h & 0x8000u) ? 0x80000000u : 0u;
    const uint32_t exp = (h >> 10) & 0x1fu;
    const uint32_t mant = h & 0x3ffu;
    uint32_t bits = 0;
    if (exp == 0u) {
        if (mant == 0u) {
            bits = sign;
        } else {
            uint32_t m = mant;
            int32_t e = -14;
            while ((m & 0x400u) == 0u) { m <<= 1; --e; }
            m &= 0x3ffu;
            bits = sign | (static_cast<uint32_t>(e + 127) << 23) | (m << 13);
        }
    } else if (exp == 31u) {
        bits = sign | 0x7f800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &bits, 4);
    return static_cast<double>(f);
}

bool scale_to_f16(double s, uint16_t & out_h, double & out_val) {
    if (!std::isfinite(s) || s < 0.0) return false;
    if (s == 0.0) { out_h = 0u; out_val = 0.0; return true; }
    const float sf = static_cast<float>(s);
    const uint16_t h = f32_to_f16_bits(sf);
    if ((h & 0x7c00u) == 0x7c00u) return false;
    if ((h & 0x7fffu) == 0u) return false; // underflow to zero for nonzero scale
    const double v = f16_bits_to_double(h);
    if (!std::isfinite(v) || v < 0.0) return false;
    out_h = h;
    out_val = v;
    return true;
}

bool signed_to_f16(double s, uint16_t & out_h, double & out_val) {
    if (!std::isfinite(s)) return false;
    if (s == 0.0) { out_h = 0u; out_val = 0.0; return true; }
    const float sf = static_cast<float>(s);
    const uint16_t h = f32_to_f16_bits(sf);
    if ((h & 0x7c00u) == 0x7c00u) return false;
    if ((h & 0x7fffu) == 0u) return false;
    const double v = f16_bits_to_double(h);
    if (!std::isfinite(v)) return false;
    out_h = h;
    out_val = v;
    return true;
}

// --- FWHT (normalized, orthonormal) -----------------------------------------

void fwht_norm(std::vector<double> & a) {
    const size_t n = a.size();
    for (size_t h = 1; h < n; h <<= 1) {
        for (size_t i = 0; i < n; i += (h << 1)) {
            for (size_t j = i; j < i + h; ++j) {
                const double x = a[j];
                const double y = a[j + h];
                a[j] = x + y;
                a[j + h] = x - y;
            }
        }
    }
    const double inv = 1.0 / std::sqrt(static_cast<double>(n));
    for (double & x : a) x *= inv;
}

inline int round_half_away(double x) {
    const double fl = std::floor(x + 0.5);
    if (x >= 0.0) return static_cast<int>(fl);
    return -static_cast<int>(std::floor(-x + 0.5));
}

inline int quant_code(double target, int bits, bool asym, double scale, double offset) {
    if (scale == 0.0) {
        if (asym) return 0;
        const int qmax = (1 << (bits - 1)) - 1;
        return qmax;
    }
    if (asym) {
        const int qmax = (1 << bits) - 1;
        double qd = (target - offset) / scale;
        if (!(qd >= 0.0)) qd = 0.0;
        if (qd > static_cast<double>(qmax)) qd = static_cast<double>(qmax);
        int q = round_half_away(qd);
        if (q < 0) q = 0;
        if (q > qmax) q = qmax;
        return q;
    }
    const int qmax = (1 << (bits - 1)) - 1;
    double qd = target / scale;
    if (!(qd >= -static_cast<double>(qmax))) qd = -double(qmax);
    if (qd > static_cast<double>(qmax)) qd = double(qmax);
    int q = round_half_away(qd);
    if (q < -qmax) q = -qmax;
    if (q > qmax) q = qmax;
    return q + qmax;
}

// --- bits / varint / SHA-256 ------------------------------------------------

struct BitWriter {
    std::vector<uint8_t> bytes;
    uint32_t acc = 0;
    int nbits = 0;
    uint64_t total_bits = 0;
    void write_bit(uint32_t bit) {
        acc |= (bit & 1u) << nbits;
        ++nbits;
        ++total_bits;
        if (nbits == 8) { bytes.push_back(static_cast<uint8_t>(acc)); acc = 0; nbits = 0; }
    }
    void write_lsb(uint32_t value, int width) {
        for (int i = 0; i < width; ++i) write_bit((value >> i) & 1u);
    }
    void flush() {
        if (nbits > 0) {
            bytes.push_back(static_cast<uint8_t>(acc));
            acc = 0;
            nbits = 0;
        }
    }
};

struct BitReader {
    const uint8_t * p = nullptr;
    size_t len = 0;
    size_t bitpos = 0;
    bool ok = true;
    bool read_bit(uint32_t & bit) {
        if (bitpos >= len * 8u) { ok = false; return false; }
        bit = (p[bitpos >> 3] >> (bitpos & 7u)) & 1u;
        ++bitpos;
        return true;
    }
    uint32_t read_lsb(int width) {
        uint32_t v = 0;
        for (int i = 0; i < width; ++i) {
            uint32_t b = 0;
            if (!read_bit(b)) return 0;
            v |= b << i;
        }
        return v;
    }
    bool finish_zero_pad(size_t & consumed_bytes) {
        if (!ok) return false;
        const size_t used = (bitpos + 7u) / 8u;
        if (used > len) { ok = false; return false; }
        for (size_t bit = bitpos; bit < used * 8u; ++bit) {
            if (((p[bit >> 3] >> (bit & 7u)) & 1u) != 0u) { ok = false; return false; }
        }
        if (used != len) { ok = false; return false; }
        consumed_bytes = used;
        return true;
    }
};

void put_varint(std::vector<uint8_t> & v, uint32_t x) {
    do {
        uint8_t b = static_cast<uint8_t>(x & 0x7fu);
        x >>= 7;
        if (x != 0u) b |= 0x80u;
        v.push_back(b);
    } while (x != 0u);
}

bool get_varint(const uint8_t * p, size_t len, size_t & pos, uint32_t & out) {
    uint32_t x = 0;
    int shift = 0;
    for (int i = 0; i < 5; ++i) {
        if (pos >= len) return false;
        const uint8_t b = p[pos++];
        x |= static_cast<uint32_t>(b & 0x7fu) << shift;
        if ((b & 0x80u) == 0u) {
            if (i > 0 && (b & 0x7fu) == 0u) return false; // overlong/noncanonical
            out = x;
            return true;
        }
        shift += 7;
    }
    return false;
}

inline uint32_t rotr32(uint32_t x, int n) { return (x >> n) | (x << (32 - n)); }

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
        w[i] = (uint32_t(block[4 * i]) << 24) | (uint32_t(block[4 * i + 1]) << 16) |
               (uint32_t(block[4 * i + 2]) << 8) | uint32_t(block[4 * i + 3]);
    }
    for (int i = 16; i < 64; ++i) {
        const uint32_t s0 = rotr32(w[i - 15], 7) ^ rotr32(w[i - 15], 18) ^ (w[i - 15] >> 3);
        const uint32_t s1 = rotr32(w[i - 2], 17) ^ rotr32(w[i - 2], 19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    uint32_t a = h[0], b = h[1], c = h[2], d = h[3];
    uint32_t e = h[4], f = h[5], g = h[6], k = h[7];
    for (int i = 0; i < 64; ++i) {
        const uint32_t s1 = rotr32(e, 6) ^ rotr32(e, 11) ^ rotr32(e, 25);
        const uint32_t ch = (e & f) ^ (~e & g);
        const uint32_t t1 = k + s1 + ch + K[i] + w[i];
        const uint32_t s0 = rotr32(a, 2) ^ rotr32(a, 13) ^ rotr32(a, 22);
        const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        const uint32_t t2 = s0 + maj;
        k = g; g = f; f = e; e = d + t1;
        d = c; c = b; b = a; a = t1 + t2;
    }
    h[0] += a; h[1] += b; h[2] += c; h[3] += d;
    h[4] += e; h[5] += f; h[6] += g; h[7] += k;
}

void sha256_buf(const uint8_t * data, size_t len, uint8_t out[32]) {
    uint32_t h[8] = {0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
                     0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u};
    size_t i = 0;
    for (; i + 64 <= len; i += 64) sha256_compress(h, data + i);
    uint8_t tail[128] = {};
    const size_t rem = len - i;
    if (rem > 0) std::memcpy(tail, data + i, rem);
    tail[rem] = 0x80u;
    const size_t total = (rem + 1 + 8 <= 64) ? 64 : 128;
    const uint64_t bitlen = static_cast<uint64_t>(len) * 8ULL;
    for (int j = 0; j < 8; ++j) tail[total - 1 - j] = static_cast<uint8_t>((bitlen >> (8 * j)) & 0xffu);
    sha256_compress(h, tail);
    if (total == 128) sha256_compress(h, tail + 64);
    for (int j = 0; j < 8; ++j) {
        out[4 * j + 0] = static_cast<uint8_t>((h[j] >> 24) & 0xffu);
        out[4 * j + 1] = static_cast<uint8_t>((h[j] >> 16) & 0xffu);
        out[4 * j + 2] = static_cast<uint8_t>((h[j] >> 8) & 0xffu);
        out[4 * j + 3] = static_cast<uint8_t>(h[j] & 0xffu);
    }
}

std::string hex32(const uint8_t d[32]) {
    static const char * hex = "0123456789abcdef";
    std::string s(64, '0');
    for (int i = 0; i < 32; ++i) {
        s[2 * i] = hex[(d[i] >> 4) & 0xfu];
        s[2 * i + 1] = hex[d[i] & 0xfu];
    }
    return s;
}

// --- entropy coders (per-row over u8 code symbols) --------------------------

std::vector<uint8_t> rle_encode(const std::vector<uint8_t> & codes) {
    std::vector<uint8_t> out;
    out.push_back(0u); // method 0 RLE
    if (codes.empty()) { put_varint(out, 0u); return out; }
    std::vector<std::pair<uint8_t, uint32_t>> runs;
    size_t i = 0;
    while (i < codes.size()) {
        size_t j = i + 1;
        while (j < codes.size() && codes[j] == codes[i]) ++j;
        runs.emplace_back(codes[i], static_cast<uint32_t>(j - i));
        i = j;
    }
    put_varint(out, static_cast<uint32_t>(runs.size()));
    for (const auto & r : runs) {
        out.push_back(r.first);
        put_varint(out, r.second);
    }
    return out;
}

struct HuffNode {
    uint64_t freq = 0;
    int min_sym = 0;
    int left = -1;
    int right = -1;
    int sym = -1;
    int id = 0;
};
struct HuffCmp {
    bool operator()(const HuffNode & a, const HuffNode & b) const {
        if (a.freq != b.freq) return a.freq > b.freq;
        if (a.min_sym != b.min_sym) return a.min_sym > b.min_sym;
        return a.id > b.id;
    }
};

bool huffman_encode(const std::vector<uint8_t> & codes, std::vector<uint8_t> & out) {
    out.clear();
    uint32_t freq[256] = {};
    for (uint8_t c : codes) ++freq[c];
    std::vector<int> syms;
    for (int s = 0; s < 256; ++s) if (freq[s] > 0) syms.push_back(s);
    if (syms.empty()) return false;
    uint8_t lengths[256] = {};
    if (syms.size() == 1) {
        lengths[syms[0]] = 0;
    } else {
        std::vector<HuffNode> nodes;
        std::priority_queue<HuffNode, std::vector<HuffNode>, HuffCmp> pq;
        for (int s : syms) {
            HuffNode n; n.freq = freq[s]; n.min_sym = s; n.sym = s; n.id = static_cast<int>(nodes.size());
            nodes.push_back(n);
            pq.push(n);
        }
        while (pq.size() > 1) {
            HuffNode a = pq.top(); pq.pop();
            HuffNode b = pq.top(); pq.pop();
            HuffNode p; p.freq = a.freq + b.freq; p.min_sym = std::min(a.min_sym, b.min_sym);
            p.sym = -1; p.left = a.id; p.right = b.id; p.id = static_cast<int>(nodes.size());
            nodes.push_back(p);
            pq.push(p);
        }
        const HuffNode root = pq.top();
        struct Frame { int node; int depth; };
        std::vector<Frame> stack;
        stack.push_back({root.id, 0});
        while (!stack.empty()) {
            Frame fr = stack.back(); stack.pop_back();
            const HuffNode & nd = nodes[static_cast<size_t>(fr.node)];
            if (nd.sym >= 0) {
                if (fr.depth > 24 || fr.depth < 1) return false;
                lengths[nd.sym] = static_cast<uint8_t>(fr.depth);
            } else {
                if (fr.depth > 24) return false;
                stack.push_back({nd.left, fr.depth + 1});
                stack.push_back({nd.right, fr.depth + 1});
            }
        }
    }
    // Canonical codes sorted by (length, symbol).
    struct SymLen { uint8_t len; uint8_t sym; };
    std::vector<SymLen> ord;
    for (int s : syms) ord.push_back({lengths[s], static_cast<uint8_t>(s)});
    std::sort(ord.begin(), ord.end(), [](const SymLen & a, const SymLen & b) {
        if (a.len != b.len) return a.len < b.len;
        return a.sym < b.sym;
    });
    uint32_t code_val[256] = {};
    if (syms.size() > 1) {
        uint32_t code = 0;
        int prev = 0;
        for (const SymLen & sl : ord) {
            const int len = sl.len;
            if (len < 1 || len > 24) return false;
            code <<= (len - prev);
            code_val[sl.sym] = code;
            ++code;
            prev = len;
        }
        if (code != (1u << ord.back().len)) return false; // Kraft check
    }
    out.push_back(1u); // method 1 Huffman
    put_u16(out, static_cast<uint16_t>(syms.size()));
    for (int s : syms) {
        out.push_back(static_cast<uint8_t>(s));
        out.push_back(lengths[s]);
    }
    if (syms.size() > 1) {
        BitWriter bw;
        for (uint8_t c : codes) {
            const int len = lengths[c];
            const uint32_t v = code_val[c];
            for (int b = len - 1; b >= 0; --b) bw.write_bit((v >> b) & 1u);
        }
        bw.flush();
        out.insert(out.end(), bw.bytes.begin(), bw.bytes.end());
    }
    return true;
}

// --- block helpers ----------------------------------------------------------

struct BlockPlan {
    int bits = 2;
    double scale = 0.0;
    double offset = 0.0;
    bool asym = false;
    uint16_t scale_h = 0;
    uint16_t offset_h = 0;
    uint8_t scale_log = 0;
    int outlier_idx = -1;
    float outlier_val = 0.0f;
    bool outlier = false;
    std::vector<uint8_t> codes; // size bs
};

struct BlockResult {
    bool ok = false;
    BlockPlan plan;
    double coeff_mse = 0.0; // over transformed block including f32 outlier/scale rounding
};

double evaluate_block_codes(const std::vector<double> & t, const BlockPlan & plan,
                            double scale, double offset, bool asym,
                            std::vector<uint8_t> * out_codes, double * out_mse) {
    const int bs = static_cast<int>(t.size());
    const int bits = plan.bits;
    const int qmax_sym = (1 << (bits - 1)) - 1;
    const int qmax_asym = (1 << bits) - 1;
    if (out_codes) out_codes->assign(static_cast<size_t>(bs), 0u);
    double mse = 0.0;
    for (int i = 0; i < bs; ++i) {
        const double target = (plan.outlier && i == plan.outlier_idx) ? 0.0 : t[static_cast<size_t>(i)];
        const int code = quant_code(target, bits, asym, scale, offset);
        if (out_codes) (*out_codes)[static_cast<size_t>(i)] = static_cast<uint8_t>(code);
        double rec = 0.0;
        if (plan.outlier && i == plan.outlier_idx) {
            rec = static_cast<double>(plan.outlier_val);
        } else if (asym) {
            const int q = std::min(std::max(code, 0), qmax_asym);
            rec = offset + static_cast<double>(q) * scale;
        } else {
            const int q = std::min(std::max(code - qmax_sym, -qmax_sym), qmax_sym);
            rec = static_cast<double>(q) * scale;
        }
        const double d = t[static_cast<size_t>(i)] - rec;
        mse += d * d;
    }
    if (out_mse) *out_mse = mse;
    return mse;
}

// Compute a symmetric/asymmetric fp16-scale plan for a block (no outlier).
bool plan_block_fp16(const std::vector<double> & t, int bits, bool asym,
                     bool try_outlier, double skew_thresh, double min_gain,
                     BlockResult & res) {
    const int bs = static_cast<int>(t.size());
    const int qmax = asym ? ((1 << bits) - 1) : ((1 << (bits - 1)) - 1);
    res = BlockResult{};
    res.plan.bits = bits;
    res.plan.asym = asym;
    auto derive = [&](const std::vector<double> & src, bool allow_outlier,
                      BlockResult & out) -> bool {
        out = BlockResult{};
        out.plan.bits = bits;
        out.plan.asym = asym;
        int outlier_idx = -1;
        double split_mse = 1e300;
        if (allow_outlier) {
            double energy = 0.0;
            int max_i = 0;
            double max_abs = 0.0;
            for (int i = 0; i < bs; ++i) {
                const double v = src[static_cast<size_t>(i)];
                energy += v * v;
                const double av = std::fabs(v);
                if (av > max_abs) { max_abs = av; max_i = i; }
            }
            if (energy > 0.0 && (max_abs * max_abs) / energy >= skew_thresh) {
                // Evaluate split with exact f32 outlier stored separately.
                BlockPlan sp = out.plan;
                sp.outlier = true;
                sp.outlier_idx = max_i;
                sp.outlier_val = static_cast<float>(src[static_cast<size_t>(max_i)]);
                std::vector<double> z = src;
                z[static_cast<size_t>(max_i)] = 0.0;
                double mn = 0.0, mx = 0.0, sc = 0.0, off = 0.0;
                uint16_t sh = 0, oh = 0;
                bool ok_scale = true;
                if (asym) {
                    mn = z[0]; mx = z[0];
                    for (double v : z) { if (v < mn) mn = v; if (v > mx) mx = v; }
                    const double raw_sc = (mx - mn) / static_cast<double>(qmax);
                    if (!scale_to_f16(raw_sc, sh, sc)) ok_scale = false;
                    if (!signed_to_f16(mn, oh, off)) ok_scale = false;
                } else {
                    double ma = 0.0;
                    for (double v : z) { const double av = std::fabs(v); if (av > ma) ma = av; }
                    const double raw_sc = ma / static_cast<double>(qmax);
                    if (!scale_to_f16(raw_sc, sh, sc)) ok_scale = false;
                }
                if (ok_scale) {
                    sp.scale_h = sh; sp.scale = sc; sp.offset_h = oh; sp.offset = off;
                    double mse = 0.0;
                    evaluate_block_codes(src, sp, sc, off, asym, nullptr, &mse);
                    split_mse = mse;
                    outlier_idx = max_i;
                }
            }
        }
        // Normal plan.
        double mn = 0.0, mx = 0.0, sc = 0.0, off = 0.0;
        uint16_t sh = 0, oh = 0;
        bool ok_scale = true;
        if (asym) {
            mn = src[0]; mx = src[0];
            for (double v : src) { if (v < mn) mn = v; if (v > mx) mx = v; }
            const double raw_sc = (mx - mn) / static_cast<double>(qmax);
            if (!scale_to_f16(raw_sc, sh, sc)) ok_scale = false;
            if (!signed_to_f16(mn, oh, off)) ok_scale = false;
        } else {
            double ma = 0.0;
            for (double v : src) { const double av = std::fabs(v); if (av > ma) ma = av; }
            const double raw_sc = ma / static_cast<double>(qmax);
            if (!scale_to_f16(raw_sc, sh, sc)) ok_scale = false;
        }
        if (!ok_scale) return false;
        out.plan.scale_h = sh; out.plan.scale = sc;
        out.plan.offset_h = oh; out.plan.offset = off;
        std::vector<uint8_t> codes;
        double mse = 0.0;
        evaluate_block_codes(src, out.plan, sc, off, asym, &codes, &mse);
        out.plan.codes = std::move(codes);
        out.coeff_mse = mse;
        out.ok = true;
        if (outlier_idx >= 0 && bs <= 256) {
            // Compare split vs normal; require meaningful gain and threshold already met.
            if (split_mse <= mse * (1.0 - min_gain) && split_mse < mse) {
                out.plan.outlier = true;
                out.plan.outlier_idx = outlier_idx;
                out.plan.outlier_val = static_cast<float>(src[static_cast<size_t>(outlier_idx)]);
                std::vector<double> z = src;
                z[static_cast<size_t>(outlier_idx)] = 0.0;
                double smn = 0.0, smx = 0.0, ssc = 0.0, soff = 0.0;
                uint16_t ssh = 0, soh = 0;
                bool sok = true;
                if (asym) {
                    smn = z[0]; smx = z[0];
                    for (double v : z) { if (v < smn) smn = v; if (v > smx) smx = v; }
                    const double raw_sc = (smx - smn) / static_cast<double>(qmax);
                    if (!scale_to_f16(raw_sc, ssh, ssc)) sok = false;
                    if (!signed_to_f16(smn, soh, soff)) sok = false;
                } else {
                    double ma = 0.0;
                    for (double v : z) { const double av = std::fabs(v); if (av > ma) ma = av; }
                    const double raw_sc = ma / static_cast<double>(qmax);
                    if (!scale_to_f16(raw_sc, ssh, ssc)) sok = false;
                }
                if (sok) {
                    out.plan.scale_h = ssh; out.plan.scale = ssc;
                    out.plan.offset_h = soh; out.plan.offset = soff;
                    evaluate_block_codes(src, out.plan, ssc, soff, asym, &out.plan.codes, &out.coeff_mse);
                } else {
                    out.plan.outlier = false; out.plan.outlier_idx = -1; out.plan.outlier_val = 0.0f;
                }
            }
        }
        return true;
    };
    return derive(t, try_outlier, res);
}

bool plan_block_mse_fp16(const std::vector<double> & t, int bits, bool asym, double & out_mse) {
    BlockResult r;
    if (!plan_block_fp16(t, bits, asym, false, 2.0, 1.0, r)) return false;
    out_mse = r.coeff_mse;
    return true;
}

// Reconstruct spatial block values from plan (matches decoder).
void reconstruct_block(const BlockPlan & plan, uint32_t bs, bool rotate, std::vector<double> & out) {
    const int bits = plan.bits;
    const int qmax_sym = (1 << (bits - 1)) - 1;
    const int qmax_asym = (1 << bits) - 1;
    out.assign(bs, 0.0);
    for (uint32_t i = 0; i < bs; ++i) {
        const uint8_t code = plan.codes[i];
        double v = 0.0;
        if (plan.outlier && static_cast<int>(i) == plan.outlier_idx) {
            v = static_cast<double>(plan.outlier_val);
        } else if (plan.asym) {
            const int q = std::min(std::max(static_cast<int>(code), 0), qmax_asym);
            v = plan.offset + static_cast<double>(q) * plan.scale;
        } else {
            const int q = std::min(std::max(static_cast<int>(code) - qmax_sym, -qmax_sym), qmax_sym);
            v = static_cast<double>(q) * plan.scale;
        }
        out[i] = v;
    }
    if (rotate) fwht_norm(out);
}

} // namespace

// ============================================================================
// Public status / primitives
// ============================================================================

const char * kv_rot_status_reason(KvRotStatus status) noexcept {
    switch (status) {
        case KvRotStatus::Ok: return "OK";
        case KvRotStatus::InvalidArgument: return "NODATA:invalid-argument";
        case KvRotStatus::InvalidConfig: return "NODATA:invalid-config";
        case KvRotStatus::EmptyInput: return "NODATA:empty-input";
        case KvRotStatus::NonFiniteInput: return "NODATA:non-finite-input";
        case KvRotStatus::ShapeMismatch: return "NODATA:shape-mismatch";
        case KvRotStatus::ScaleOverflow: return "NODATA:scale-overflow";
        case KvRotStatus::ErrorBudgetUnsatisfiable: return "NODATA:error-budget-unsatisfiable";
        case KvRotStatus::EncodeLimit: return "NODATA:encode-limit";
        case KvRotStatus::TruncatedWire: return "RED:truncated-wire";
        case KvRotStatus::BadMagic: return "RED:bad-magic";
        case KvRotStatus::UnsupportedVersion: return "RED:unsupported-version";
        case KvRotStatus::MalformedHeader: return "RED:malformed-header";
        case KvRotStatus::ChecksumMismatch: return "RED:checksum-mismatch";
        case KvRotStatus::DigestMismatch: return "RED:digest-mismatch";
        case KvRotStatus::MalformedPayload: return "RED:malformed-payload";
        case KvRotStatus::NonCanonical: return "RED:non-canonical";
        case KvRotStatus::DecodeLimit: return "RED:decode-limit";
        case KvRotStatus::TrailingData: return "RED:trailing-data";
    }
    return "RED:unknown-status";
}

uint64_t kv_rot_fnv1a64(const uint8_t * data, size_t len) noexcept {
    uint64_t h = kFnvOffset;
    if (!data) return h;
    for (size_t i = 0; i < len; ++i) {
        h ^= static_cast<uint64_t>(data[i]);
        h *= kFnvPrime;
    }
    return h;
}

void kv_rot_sha256(const uint8_t * data, size_t len, uint8_t out[32]) noexcept {
    sha256_buf(data, len, out);
}

std::string kv_rot_sha256_hex(const void * data, size_t len) {
    uint8_t d[32];
    sha256_buf(static_cast<const uint8_t *>(data), len, d);
    return hex32(d);
}

bool kv_rot_config_valid(const KvRotConfig & cfg, std::string * reason) noexcept {
    auto fail = [&](const char * r) { if (reason) *reason = r; return false; };
    if (cfg.block_size < 1u || cfg.block_size > kKvRotMaxBlockSize) return fail("block_size-out-of-range");
    if (cfg.rotate && (cfg.block_size < 2u || !is_pow2(cfg.block_size))) return fail("rotate-requires-power-of-two-block");
    if (cfg.bits < kKvRotMinBits || cfg.bits > kKvRotMaxBits) return fail("bits-out-of-range");
    if (cfg.min_bits < kKvRotMinBits || cfg.min_bits > kKvRotMaxBits) return fail("min_bits-out-of-range");
    if (cfg.max_bits < kKvRotMinBits || cfg.max_bits > kKvRotMaxBits) return fail("max_bits-out-of-range");
    if (cfg.min_bits > cfg.max_bits) return fail("min_bits-greater-than-max_bits");
    if (!std::isfinite(cfg.target_rel_error) || cfg.target_rel_error < 0.0 || cfg.target_rel_error > 1.0)
        return fail("target_rel_error-out-of-range");
    if (cfg.scale_format == KvRotScaleFormat::RowLog8 &&
        cfg.quant_mode != KvRotQuantMode::Symmetric) return fail("row-log8-requires-symmetric");
    if (!std::isfinite(cfg.outlier_energy_threshold) ||
        cfg.outlier_energy_threshold < 0.0 || cfg.outlier_energy_threshold > 1.0)
        return fail("outlier-energy-threshold-out-of-range");
    if (!std::isfinite(cfg.outlier_min_error_gain) ||
        cfg.outlier_min_error_gain < 0.0 || cfg.outlier_min_error_gain > 1.0)
        return fail("outlier-min-error-gain-out-of-range");
    if (cfg.max_rows == 0u || cfg.max_rows > kKvRotMaxRows) return fail("max_rows-out-of-range");
    if (cfg.max_width == 0u || cfg.max_width > kKvRotMaxWidth) return fail("max_width-out-of-range");
    if (cfg.max_elements == 0u || cfg.max_elements > kKvRotHardMaxElements) return fail("max_elements-out-of-range");
    if (cfg.max_wire_bytes < kKvRotHeaderBytes + kKvRotTrailerBytes ||
        cfg.max_wire_bytes > kKvRotHardMaxWireBytes) return fail("max_wire_bytes-out-of-range");
    if (reason) reason->clear();
    return true;
}

bool kv_rot_limits_valid(const KvRotLimits & limits, std::string * reason) noexcept {
    auto fail = [&](const char * r) { if (reason) *reason = r; return false; };
    if (limits.max_rows == 0u || limits.max_rows > kKvRotMaxRows) return fail("max_rows-out-of-range");
    if (limits.max_width == 0u || limits.max_width > kKvRotMaxWidth) return fail("max_width-out-of-range");
    if (limits.max_elements == 0u || limits.max_elements > kKvRotHardMaxElements) return fail("max_elements-out-of-range");
    if (limits.max_wire_bytes < kKvRotHeaderBytes + kKvRotTrailerBytes ||
        limits.max_wire_bytes > kKvRotHardMaxWireBytes) return fail("max_wire_bytes-out-of-range");
    if (limits.max_blocks == 0u || limits.max_blocks > kKvRotHardMaxBlocks) return fail("max_blocks-out-of-range");
    if (reason) reason->clear();
    return true;
}

// ============================================================================
// Encoder internals
// ============================================================================

namespace {

struct RowAcc {
    uint64_t scale_bytes = 0;
    uint64_t code_bytes = 0;
    uint64_t metadata_bytes = 0;
    uint64_t code_bits = 0;
    uint32_t outlier_blocks = 0;
    uint32_t entropy_rows = 0;
    uint32_t rle_rows = 0;
    uint32_t huffman_rows = 0;
    uint32_t bits_used_min = 0;
    uint32_t bits_used_max = 0;
    uint32_t bits_histogram[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};
    double sum_sq_err = 0.0;
    double sum_abs_err = 0.0;
    double max_abs_err = 0.0;
};

enum class RowOutcome { Ok, RawRow, Error };

void add_row_acc(RowAcc & acc, const RowAcc & r) {
    acc.scale_bytes += r.scale_bytes;
    acc.code_bytes += r.code_bytes;
    acc.metadata_bytes += r.metadata_bytes;
    acc.code_bits += r.code_bits;
    acc.outlier_blocks += r.outlier_blocks;
    acc.entropy_rows += r.entropy_rows;
    acc.rle_rows += r.rle_rows;
    acc.huffman_rows += r.huffman_rows;
    if (r.bits_used_min > 0) {
        if (acc.bits_used_min == 0 || r.bits_used_min < acc.bits_used_min) acc.bits_used_min = r.bits_used_min;
    }
    if (r.bits_used_max > acc.bits_used_max) acc.bits_used_max = r.bits_used_max;
    for (int b = 0; b < 9; ++b) acc.bits_histogram[b] += r.bits_histogram[b];
    acc.sum_sq_err += r.sum_sq_err;
    acc.sum_abs_err += r.sum_abs_err;
    if (r.max_abs_err > acc.max_abs_err) acc.max_abs_err = r.max_abs_err;
}

RowOutcome encode_quantized_row(const float * row, uint32_t width, uint32_t bpr,
                                uint32_t bs, const KvRotConfig & cfg, bool use_log8,
                                std::vector<uint8_t> & body, RowAcc & acc,
                                KvRotStatus & status) {
    const bool asym = cfg.quant_mode == KvRotQuantMode::Asymmetric;
    const bool adaptive = cfg.bit_mode == KvRotBitMode::Adaptive;

    // Transform all blocks (zero-padded to block_size).
    std::vector<std::vector<double>> blocks(bpr, std::vector<double>(bs, 0.0));
    for (uint32_t bi = 0; bi < bpr; ++bi) {
        std::vector<double> & t = blocks[bi];
        const uint32_t base = bi * bs;
        for (uint32_t j = 0; j < bs; ++j) {
            if (base + j < width) t[j] = static_cast<double>(row[base + j]);
        }
        if (cfg.rotate) fwht_norm(t);
    }

    std::vector<int> bits(bpr, static_cast<int>(cfg.bits));
    if (adaptive) {
        double row_energy = 0.0;
        for (uint32_t i = 0; i < width; ++i) {
            const double v = static_cast<double>(row[i]);
            row_energy += v * v;
        }
        const double budget = cfg.target_rel_error * cfg.target_rel_error * row_energy;
        const int lo = cfg.min_bits;
        const int hi = cfg.max_bits;
        std::vector<std::array<double, 9>> mse(static_cast<size_t>(bpr));
        for (uint32_t bi = 0; bi < bpr; ++bi) {
            mse[bi].fill(1e300);
            for (int b = lo; b <= hi; ++b) {
                double m = 0.0;
                if (!plan_block_mse_fp16(blocks[bi], b, asym, m)) m = std::numeric_limits<double>::infinity();
                mse[bi][static_cast<size_t>(b)] = m;
            }
            bits[bi] = lo;
        }
        double total_mse = 0.0;
        bool any_valid = true;
        for (uint32_t bi = 0; bi < bpr; ++bi) {
            if (!std::isfinite(mse[bi][static_cast<size_t>(lo)])) any_valid = false;
            total_mse += mse[bi][static_cast<size_t>(lo)];
        }
        if (!any_valid) {
            bool some = false;
            for (uint32_t bi = 0; bi < bpr; ++bi)
                for (int b = lo; b <= hi; ++b)
                    if (std::isfinite(mse[bi][static_cast<size_t>(b)])) some = true;
            if (!some) { status = KvRotStatus::ScaleOverflow; return RowOutcome::Error; }
        }
        while (total_mse > budget) {
            double best_gain = 0.0;
            int best_b = -1;
            for (uint32_t bi = 0; bi < bpr; ++bi) {
                const int b = bits[bi];
                if (b >= hi) continue;
                const double cur = mse[bi][static_cast<size_t>(b)];
                const double nxt = mse[bi][static_cast<size_t>(b + 1)];
                double gain = 0.0;
                if (std::isfinite(cur) && std::isfinite(nxt)) gain = cur - nxt;
                else if (!std::isfinite(cur) && std::isfinite(nxt)) gain = 1e299;
                if (gain > best_gain + 1e-300 || (gain > 0.0 && gain == best_gain && best_b < 0)) {
                    best_gain = gain;
                    best_b = static_cast<int>(bi);
                }
            }
            if (best_b < 0) break;
            const int b = bits[static_cast<size_t>(best_b)];
            const double cur = mse[static_cast<size_t>(best_b)][static_cast<size_t>(b)];
            const double nxt = mse[static_cast<size_t>(best_b)][static_cast<size_t>(b + 1)];
            if (std::isfinite(cur) && std::isfinite(nxt)) total_mse -= (cur - nxt);
            else total_mse = std::isfinite(total_mse) ? total_mse : 1e300;
            bits[static_cast<size_t>(best_b)] = b + 1;
        }
        if (total_mse > budget) {
            // Budget cannot be met even at max bits (or unavailable scales).
            if (cfg.allow_raw_fallback) return RowOutcome::RawRow;
            status = KvRotStatus::ErrorBudgetUnsatisfiable;
            return RowOutcome::Error;
        }
    }

    RowAcc local;
    // Adaptive per-block bit-width map is written before the scale section.
    if (adaptive) {
        BitWriter mapw;
        for (uint32_t bi = 0; bi < bpr; ++bi) mapw.write_lsb(static_cast<uint32_t>(bits[bi] - 2), 3);
        mapw.flush();
        body.insert(body.end(), mapw.bytes.begin(), mapw.bytes.end());
        local.metadata_bytes += mapw.bytes.size();
    }
    std::vector<BlockPlan> plans(bpr);
    uint32_t outlier_count = 0;
    if (use_log8) {
        if (asym) { status = KvRotStatus::InvalidConfig; return RowOutcome::Error; }
        // Outlier split selection (only for strongly skewed blocks).
        std::vector<uint8_t> out_flag(bpr, 0u);
        std::vector<int> out_idx(bpr, -1);
        std::vector<float> out_val(bpr, 0.0f);
        if (cfg.allow_outlier_split && bs <= 256) {
            for (uint32_t bi = 0; bi < bpr; ++bi) {
                BlockResult r;
                if (plan_block_fp16(blocks[bi], bits[bi], false, true,
                                    cfg.outlier_energy_threshold, cfg.outlier_min_error_gain, r) &&
                    r.plan.outlier) {
                    out_flag[bi] = 1u;
                    out_idx[bi] = r.plan.outlier_idx;
                    out_val[bi] = r.plan.outlier_val;
                    ++outlier_count;
                }
            }
        }
        std::vector<double> target(bpr, 0.0);
        std::vector<uint16_t> target_h(bpr, 0);
        std::vector<double> target_val(bpr, 0.0);
        for (uint32_t bi = 0; bi < bpr; ++bi) {
            const int qmax = (1 << (bits[bi] - 1)) - 1;
            double ma = 0.0;
            for (uint32_t j = 0; j < bs; ++j) {
                if (out_flag[bi] && static_cast<int>(j) == out_idx[bi]) continue;
                const double av = std::fabs(blocks[bi][j]);
                if (av > ma) ma = av;
            }
            const double raw_sc = ma / static_cast<double>(qmax);
            if (raw_sc == 0.0) {
                target[bi] = 0.0; target_h[bi] = 0; target_val[bi] = 0.0;
                continue;
            }
            uint16_t h = 0; double hv = 0.0;
            if (!scale_to_f16(raw_sc, h, hv)) {
                if (cfg.allow_raw_fallback) return RowOutcome::RawRow;
                status = KvRotStatus::ScaleOverflow; return RowOutcome::Error;
            }
            target[bi] = raw_sc; target_h[bi] = h; target_val[bi] = hv;
        }
        double min_pos = 0.0, max_pos = 0.0;
        bool have_pos = false;
        for (uint32_t bi = 0; bi < bpr; ++bi) {
            if (target_val[bi] > 0.0) {
                if (!have_pos || target_val[bi] < min_pos) min_pos = target_val[bi];
                if (!have_pos || target_val[bi] > max_pos) max_pos = target_val[bi];
                have_pos = true;
            }
        }
        uint16_t min_h = 0, span_h = 0;
        double min_val = 0.0, span_val = 0.0;
        if (have_pos) {
            if (!scale_to_f16(min_pos, min_h, min_val)) {
                if (cfg.allow_raw_fallback) return RowOutcome::RawRow;
                status = KvRotStatus::ScaleOverflow; return RowOutcome::Error;
            }
            const double span = (max_pos > min_pos) ? std::log2(max_pos / min_pos) : 0.0;
            if (!scale_to_f16(span, span_h, span_val)) {
                if (cfg.allow_raw_fallback) return RowOutcome::RawRow;
                status = KvRotStatus::ScaleOverflow; return RowOutcome::Error;
            }
        }
        const size_t scale_start = body.size();
        put_u16(body, min_h);
        put_u16(body, span_h);
        // Choose the grid scale that minimizes block MSE (search nearby grid
        // points; deterministic tie-break to the lower code).
        std::vector<uint8_t> qcodes(bpr, 0u);
        for (uint32_t bi = 0; bi < bpr; ++bi) {
            BlockPlan & pl = plans[bi];
            pl.bits = bits[bi];
            pl.asym = false;
            pl.outlier = out_flag[bi] != 0u;
            pl.outlier_idx = out_idx[bi];
            pl.outlier_val = out_val[bi];
            pl.offset = 0.0;
            pl.scale_h = 0;
            std::vector<int> cand;
            if (!have_pos) {
                cand.push_back(0);
            } else if (span_val <= 0.0) {
                cand.push_back(0);
            } else if (target_val[bi] <= 0.0) {
                cand.push_back(0);
            } else {
                const double raw = std::log2(target_val[bi] / min_val) / span_val * 255.0;
                const int base = static_cast<int>(std::floor(raw));
                for (int d = -1; d <= 2; ++d) {
                    int q = base + d;
                    if (q < 0) q = 0;
                    if (q > 255) q = 255;
                    cand.push_back(q);
                }
            }
            std::sort(cand.begin(), cand.end());
            cand.erase(std::unique(cand.begin(), cand.end()), cand.end());
            double best_mse = 0.0;
            int best_q = -1;
            std::vector<uint8_t> best_codes;
            double best_scale = 0.0;
            for (int q : cand) {
                double sc = 0.0;
                if (have_pos && min_val > 0.0) {
                    sc = (span_val > 0.0)
                        ? min_val * std::exp2(static_cast<double>(q) * span_val / 255.0)
                        : min_val;
                }
                if (!std::isfinite(sc) || sc < 0.0) continue;
                BlockPlan probe = pl;
                std::vector<uint8_t> tc;
                double tm = 0.0;
                evaluate_block_codes(blocks[bi], probe, sc, 0.0, false, &tc, &tm);
                if (best_q < 0 || tm < best_mse - 1e-300) {
                    best_q = q; best_mse = tm; best_codes = std::move(tc); best_scale = sc;
                }
            }
            if (best_q < 0) {
                if (cfg.allow_raw_fallback) return RowOutcome::RawRow;
                status = KvRotStatus::ScaleOverflow; return RowOutcome::Error;
            }
            pl.scale_log = static_cast<uint8_t>(best_q);
            pl.scale = best_scale;
            pl.codes = std::move(best_codes);
            qcodes[bi] = static_cast<uint8_t>(best_q);
        }
        for (uint32_t bi = 0; bi < bpr; ++bi) body.push_back(qcodes[bi]);
        local.scale_bytes += body.size() - scale_start;
    } else {
        for (uint32_t bi = 0; bi < bpr; ++bi) {
            BlockResult r;
            const bool try_outlier = cfg.allow_outlier_split && bs <= 256;
            if (!plan_block_fp16(blocks[bi], bits[bi], asym, try_outlier,
                                 cfg.outlier_energy_threshold, cfg.outlier_min_error_gain, r)) {
                if (cfg.allow_raw_fallback) return RowOutcome::RawRow;
                status = KvRotStatus::ScaleOverflow;
                return RowOutcome::Error;
            }
            plans[bi] = std::move(r.plan);
            if (plans[bi].outlier) ++outlier_count;
        }
        const size_t scale_start = body.size();
        for (uint32_t bi = 0; bi < bpr; ++bi) put_u16(body, plans[bi].scale_h);
        if (asym) {
            for (uint32_t bi = 0; bi < bpr; ++bi) put_u16(body, plans[bi].offset_h);
        }
        local.scale_bytes = body.size() - scale_start;
    }
    if (outlier_count > 0) {
        const size_t out_start = body.size();
        const size_t flag_bytes = (static_cast<size_t>(bpr) + 7u) / 8u;
        std::vector<uint8_t> flags(flag_bytes, 0u);
        for (uint32_t bi = 0; bi < bpr; ++bi) {
            if (plans[bi].outlier) flags[bi >> 3] |= static_cast<uint8_t>(1u << (bi & 7u));
        }
        body.insert(body.end(), flags.begin(), flags.end());
        for (uint32_t bi = 0; bi < bpr; ++bi) {
            if (!plans[bi].outlier) continue;
            body.push_back(static_cast<uint8_t>(plans[bi].outlier_idx));
            put_f32(body, plans[bi].outlier_val);
        }
        local.metadata_bytes += body.size() - out_start;
        local.outlier_blocks = outlier_count;
    }

    // Assemble code symbol stream and fixed bit packing.
    std::vector<uint8_t> codes;
    codes.reserve(static_cast<size_t>(bpr) * bs);
    BitWriter bw;
    uint64_t total_bits = 0;
    for (uint32_t bi = 0; bi < bpr; ++bi) {
        const BlockPlan & pl = plans[bi];
        for (uint32_t j = 0; j < bs; ++j) {
            const uint8_t c = pl.codes[j];
            codes.push_back(c);
            bw.write_lsb(c, pl.bits);
        }
        total_bits += static_cast<uint64_t>(bs) * static_cast<uint64_t>(pl.bits);
        ++local.bits_histogram[pl.bits];
        if (local.bits_used_min == 0 || static_cast<uint32_t>(pl.bits) < local.bits_used_min)
            local.bits_used_min = static_cast<uint32_t>(pl.bits);
        if (static_cast<uint32_t>(pl.bits) > local.bits_used_max)
            local.bits_used_max = static_cast<uint32_t>(pl.bits);
    }
    bw.flush();
    local.code_bits = total_bits;

    uint8_t row_tag = 0u;
    if (outlier_count > 0) row_tag |= kRowOutlier;

    bool entropy_chosen = false;
    std::vector<uint8_t> chosen;
    if (cfg.allow_entropy) {
        std::vector<uint8_t> rle = rle_encode(codes);
        std::vector<uint8_t> huff;
        const bool huff_ok = huffman_encode(codes, huff);
        const size_t best = std::min(rle.size(), huff_ok ? huff.size() : static_cast<size_t>(SIZE_MAX));
        if (best < bw.bytes.size()) {
            if (huff_ok && huff.size() < rle.size()) {
                chosen = std::move(huff);
                local.huffman_rows = 1;
            } else {
                chosen = std::move(rle);
                local.rle_rows = 1;
            }
            entropy_chosen = true;
            local.entropy_rows = 1;
            row_tag |= kRowEntropy;
            local.code_bytes = chosen.size();
        }
    }
    if (!entropy_chosen) {
        chosen = std::move(bw.bytes);
        local.code_bytes = chosen.size();
    }
    body.insert(body.end(), chosen.begin(), chosen.end());

    // Measure exact decoded-row error (same float reconstruction as decoder).
    std::vector<double> rec;
    for (uint32_t bi = 0; bi < bpr; ++bi) {
        reconstruct_block(plans[bi], bs, cfg.rotate, rec);
        const uint32_t base = bi * bs;
        const uint32_t cnt = (base < width) ? std::min(bs, width - base) : 0u;
        for (uint32_t j = 0; j < cnt; ++j) {
            const float orig = row[base + j];
            const float got = static_cast<float>(rec[j]);
            const double d = static_cast<double>(orig) - static_cast<double>(got);
            const double ad = std::fabs(d);
            local.sum_sq_err += d * d;
            local.sum_abs_err += ad;
            if (ad > local.max_abs_err) local.max_abs_err = ad;
        }
    }

    if (adaptive) {
        double row_energy = 0.0;
        for (uint32_t i = 0; i < width; ++i) {
            const double v = static_cast<double>(row[i]);
            row_energy += v * v;
        }
        const double budget = cfg.target_rel_error * cfg.target_rel_error * row_energy;
        if (local.sum_sq_err > budget * (1.0 + 1e-9) + 1e-300) {
            if (cfg.allow_raw_fallback) return RowOutcome::RawRow;
            status = KvRotStatus::ErrorBudgetUnsatisfiable;
            return RowOutcome::Error;
        }
    }

    // Prepend row tag to the body.
    body.insert(body.begin(), row_tag);
    local.metadata_bytes += 1;
    acc = local;
    return RowOutcome::Ok;
}

} // namespace

// ============================================================================
// Encode
// ============================================================================

KvRotStatus kv_rot_encode(const float * data, uint32_t rows, uint32_t width,
                          const KvRotConfig & cfg, std::vector<uint8_t> & wire,
                          KvRotStats * stats) {
    wire.clear();
    if (stats) *stats = KvRotStats{};
    std::string why;
    if (!kv_rot_config_valid(cfg, &why)) {
        if (stats) stats->status = KvRotStatus::InvalidConfig;
        return KvRotStatus::InvalidConfig;
    }
    if (!data) {
        if (stats) stats->status = KvRotStatus::InvalidArgument;
        return KvRotStatus::InvalidArgument;
    }
    if (rows == 0u || width == 0u) {
        if (stats) stats->status = KvRotStatus::EmptyInput;
        return KvRotStatus::EmptyInput;
    }
    if (rows > cfg.max_rows || width > cfg.max_width || width > kKvRotMaxWidth) {
        if (stats) stats->status = KvRotStatus::EncodeLimit;
        return KvRotStatus::EncodeLimit;
    }
    const uint64_t elements = static_cast<uint64_t>(rows) * static_cast<uint64_t>(width);
    if (elements > cfg.max_elements || elements > kKvRotHardMaxElements) {
        if (stats) stats->status = KvRotStatus::EncodeLimit;
        return KvRotStatus::EncodeLimit;
    }
    const uint64_t bpr64 = (static_cast<uint64_t>(width) + cfg.block_size - 1u) / cfg.block_size;
    const uint64_t total_blocks64 = static_cast<uint64_t>(rows) * bpr64;
    if (bpr64 > 0xffffffffull || total_blocks64 > 0xffffffffull ||
        total_blocks64 > kKvRotHardMaxBlocks) {
        if (stats) stats->status = KvRotStatus::EncodeLimit;
        return KvRotStatus::EncodeLimit;
    }
    for (uint64_t i = 0; i < elements; ++i) {
        if (!std::isfinite(data[i])) {
            if (stats) stats->status = KvRotStatus::NonFiniteInput;
            return KvRotStatus::NonFiniteInput;
        }
    }

    const uint32_t bpr = static_cast<uint32_t>(bpr64);
    const uint32_t bs = cfg.block_size;
    const bool asym = cfg.quant_mode == KvRotQuantMode::Asymmetric;
    const bool adaptive = cfg.bit_mode == KvRotBitMode::Adaptive;
    bool use_log8 = false;
    if (cfg.scale_format == KvRotScaleFormat::RowLog8) use_log8 = true;
    else if (cfg.scale_format == KvRotScaleFormat::Auto) {
        use_log8 = !asym;
    }
    if (use_log8 && asym) {
        if (stats) stats->status = KvRotStatus::InvalidConfig;
        return KvRotStatus::InvalidConfig;
    }

    const bool force_raw = cfg.lossless_raw;
    std::vector<uint8_t> payload;
    if (force_raw) {
        const uint64_t raw_total = elements * 4ull;
        if (raw_total > 0xffffffffull || raw_total + kKvRotHeaderBytes + kKvRotTrailerBytes > cfg.max_wire_bytes) {
            if (stats) stats->status = KvRotStatus::EncodeLimit;
            return KvRotStatus::EncodeLimit;
        }
        payload.reserve(static_cast<size_t>(raw_total));
        for (uint64_t i = 0; i < elements; ++i) put_f32(payload, data[i]);
    } else {
        payload.reserve(static_cast<size_t>(std::min<uint64_t>(
            static_cast<uint64_t>(cfg.max_wire_bytes), elements + kKvRotHeaderBytes + kKvRotTrailerBytes)));
        RowAcc acc;
        uint32_t raw_rows_used = 0;
        for (uint32_t r = 0; r < rows; ++r) {
            const float * row = data + static_cast<size_t>(r) * width;
            std::vector<uint8_t> body;
            RowAcc row_acc;
            KvRotStatus st = KvRotStatus::Ok;
            const RowOutcome oc = encode_quantized_row(row, width, bpr, bs, cfg, use_log8,
                                                        body, row_acc, st);
            if (oc == RowOutcome::Error) {
                if (stats) stats->status = st;
                return st;
            }
            if (oc == RowOutcome::RawRow) {
                if (!cfg.allow_raw_fallback) {
                    if (stats) stats->status = KvRotStatus::ErrorBudgetUnsatisfiable;
                    return KvRotStatus::ErrorBudgetUnsatisfiable;
                }
                payload.push_back(kRowRaw);
                for (uint32_t i = 0; i < width; ++i) put_f32(payload, row[i]);
                ++raw_rows_used;
                if (payload.size() > cfg.max_wire_bytes) {
                    if (stats) stats->status = KvRotStatus::EncodeLimit;
                    return KvRotStatus::EncodeLimit;
                }
                continue;
            }
            if (payload.size() + body.size() > cfg.max_wire_bytes) {
                if (stats) stats->status = KvRotStatus::EncodeLimit;
                return KvRotStatus::EncodeLimit;
            }
            payload.insert(payload.end(), body.begin(), body.end());
            add_row_acc(acc, row_acc);
        }
        // Global exact raw fallback when the lossy payload is no smaller.
        if (cfg.allow_raw_fallback && payload.size() >= elements * 4ull) {
            payload.clear();
            payload.reserve(static_cast<size_t>(elements * 4ull));
            for (uint64_t i = 0; i < elements; ++i) put_f32(payload, data[i]);
            // Force global raw lane.
            // stats rebuilt below via force_raw_effective
            // Reuse flow with a local flag.
            const uint64_t raw_total = elements * 4ull;
            if (raw_total > 0xffffffffull) {
                if (stats) stats->status = KvRotStatus::EncodeLimit;
                return KvRotStatus::EncodeLimit;
            }
            std::vector<uint8_t> header(kKvRotHeaderBytes, 0u);
            std::memcpy(header.data(), kMagic, 4);
            write_u16(header.data() + 4, kKvRotWireVersion);
            uint8_t flags = kFlagLosslessRaw;
            if (cfg.rotate) flags |= kFlagRotate;
            if (asym) flags |= kFlagAsymmetric;
            if (adaptive) flags |= kFlagAdaptive;
            if (cfg.allow_entropy) flags |= kFlagEntropy;
            if (cfg.allow_outlier_split) flags |= kFlagOutlier;
            if (use_log8) flags |= kFlagScaleLog8;
            if (cfg.allow_raw_fallback) flags |= kFlagRowRawAllowed;
            header[6] = flags;
            header[7] = adaptive ? static_cast<uint8_t>((cfg.min_bits & 0xfu) | ((cfg.max_bits & 0xfu) << 4))
                                 : static_cast<uint8_t>(cfg.bits & 0xfu);
            write_u16(header.data() + 8, static_cast<uint16_t>(bs));
            write_u16(header.data() + 10, static_cast<uint16_t>(width));
            write_u32(header.data() + 12, rows);
            write_u32(header.data() + 16, static_cast<uint32_t>(total_blocks64));
            write_u32(header.data() + 20, static_cast<uint32_t>(payload.size()));
            std::vector<uint8_t> wire_tmp = header;
            wire_tmp.insert(wire_tmp.end(), payload.begin(), payload.end());
            // Checksum: FNV-1a over header[0..24) then payload.
            {
                uint64_t fh = kFnvOffset;
                for (size_t i = 0; i < 24; ++i) { fh ^= wire_tmp[i]; fh *= kFnvPrime; }
                for (uint8_t b : payload) { fh ^= b; fh *= kFnvPrime; }
                write_u64(wire_tmp.data() + 24, fh);
            }
            uint8_t dig[32];
            sha256_buf(wire_tmp.data(), wire_tmp.size(), dig);
            wire_tmp.insert(wire_tmp.end(), dig, dig + 32);
            if (wire_tmp.size() > cfg.max_wire_bytes) {
                if (stats) stats->status = KvRotStatus::EncodeLimit;
                return KvRotStatus::EncodeLimit;
            }
            wire = std::move(wire_tmp);
            if (stats) {
                KvRotStats s;
                s.rows = rows; s.width = width; s.block_size = bs;
                s.blocks_per_row = bpr; s.total_blocks = static_cast<uint32_t>(total_blocks64);
                s.elements = elements; s.coded_values = static_cast<uint64_t>(rows) * bpr * bs;
                s.raw_bytes = elements * 4ull;
                s.payload_bytes = payload.size();
                s.wire_bytes = wire.size();
                s.metadata_bytes = s.wire_bytes;
                s.raw_rows = rows;
                s.compression_ratio = s.raw_bytes ? double(s.raw_bytes) / double(s.wire_bytes) : 1.0;
                s.memory_ratio = s.raw_bytes ? double(s.wire_bytes) / double(s.raw_bytes) : 1.0;
                s.bits_per_value = double(s.wire_bytes) * 8.0 / double(elements);
                s.rotated = cfg.rotate; s.asymmetric = asym; s.adaptive = adaptive;
                s.row_log8_scales = use_log8;
                s.lossless = true; s.raw_fallback_used = true;
                s.status = KvRotStatus::Ok;
                *stats = s;
            }
            return KvRotStatus::Ok;
        }
        if (stats) {
            // Success stats filled after wire assembly using acc below.
            // Stash acc via lambda later; handled by recomputing? Store in local static variable not good.
            // We'll fill after header assembly using a saved local.
        }
        // Save accumulator in a local variable accessible after header build.
        const RowAcc saved_acc = acc;
        if (payload.size() > 0xffffffffull) {
            if (stats) stats->status = KvRotStatus::EncodeLimit;
            return KvRotStatus::EncodeLimit;
        }
        std::vector<uint8_t> header(kKvRotHeaderBytes, 0u);
        std::memcpy(header.data(), kMagic, 4);
        write_u16(header.data() + 4, kKvRotWireVersion);
        uint8_t flags = 0u;
        if (cfg.rotate) flags |= kFlagRotate;
        if (asym) flags |= kFlagAsymmetric;
        if (adaptive) flags |= kFlagAdaptive;
        if (cfg.allow_entropy) flags |= kFlagEntropy;
        if (cfg.allow_outlier_split) flags |= kFlagOutlier;
        if (use_log8) flags |= kFlagScaleLog8;
        if (cfg.allow_raw_fallback) flags |= kFlagRowRawAllowed;
        header[6] = flags;
        header[7] = adaptive ? static_cast<uint8_t>((cfg.min_bits & 0xfu) | ((cfg.max_bits & 0xfu) << 4))
                             : static_cast<uint8_t>(cfg.bits & 0xfu);
        write_u16(header.data() + 8, static_cast<uint16_t>(bs));
        write_u16(header.data() + 10, static_cast<uint16_t>(width));
        write_u32(header.data() + 12, rows);
        write_u32(header.data() + 16, static_cast<uint32_t>(total_blocks64));
        write_u32(header.data() + 20, static_cast<uint32_t>(payload.size()));
        wire = header;
        wire.insert(wire.end(), payload.begin(), payload.end());
        {
            uint64_t fh = kFnvOffset;
            for (size_t i = 0; i < 24; ++i) { fh ^= wire[i]; fh *= kFnvPrime; }
            for (uint64_t i = 0; i < payload.size(); ++i) {
                const uint8_t b = wire[kKvRotHeaderBytes + static_cast<size_t>(i)];
                fh ^= b; fh *= kFnvPrime;
            }
            write_u64(wire.data() + 24, fh);
        }
        uint8_t dig[32];
        sha256_buf(wire.data(), wire.size(), dig);
        wire.insert(wire.end(), dig, dig + 32);
        if (wire.size() > cfg.max_wire_bytes) {
            wire.clear();
            if (stats) stats->status = KvRotStatus::EncodeLimit;
            return KvRotStatus::EncodeLimit;
        }
        if (stats) {
            KvRotStats s;
            s.rows = rows; s.width = width; s.block_size = bs;
            s.blocks_per_row = bpr; s.total_blocks = static_cast<uint32_t>(total_blocks64);
            s.elements = elements;
            s.coded_values = static_cast<uint64_t>(rows) * bpr * bs;
            s.raw_bytes = elements * 4ull;
            s.payload_bytes = payload.size();
            s.wire_bytes = wire.size();
            s.scale_bytes = saved_acc.scale_bytes;
            s.code_bytes = saved_acc.code_bytes;
            s.code_bytes = saved_acc.code_bytes;
            s.metadata_bytes = s.wire_bytes >= s.scale_bytes + s.code_bytes
                                   ? s.wire_bytes - s.scale_bytes - s.code_bytes : 0;
            s.code_bits_total = static_cast<uint32_t>(std::min<uint64_t>(saved_acc.code_bits, 0xffffffffull));
            s.entropy_rows = saved_acc.entropy_rows;
            s.rle_rows = saved_acc.rle_rows;
            s.huffman_rows = saved_acc.huffman_rows;
            s.outlier_blocks = saved_acc.outlier_blocks;
            s.raw_rows = raw_rows_used;
            s.bits_used_min = saved_acc.bits_used_min;
            s.bits_used_max = saved_acc.bits_used_max;
            for (int b = 0; b < 9; ++b) s.bits_histogram[b] = saved_acc.bits_histogram[b];
            s.compression_ratio = s.raw_bytes ? double(s.raw_bytes) / double(s.wire_bytes) : 1.0;
            s.memory_ratio = s.raw_bytes ? double(s.wire_bytes) / double(s.raw_bytes) : 1.0;
            s.bits_per_value = double(s.wire_bytes) * 8.0 / double(elements);
            s.rel_frobenius_error = saved_acc.sum_sq_err > 0.0
                ? std::sqrt(saved_acc.sum_sq_err) / std::max(std::sqrt(double(1)), 1.0) : 0.0;
            // Relative Frobenius error must use input Frobenius norm.
            double norm2 = 0.0;
            for (uint64_t i = 0; i < elements; ++i) {
                const double v = static_cast<double>(data[i]);
                norm2 += v * v;
            }
            s.rel_frobenius_error = (norm2 > 0.0) ? std::sqrt(saved_acc.sum_sq_err / norm2) : 0.0;
            s.mae = elements ? saved_acc.sum_abs_err / double(elements) : 0.0;
            s.max_abs_error = saved_acc.max_abs_err;
            s.rotated = cfg.rotate; s.asymmetric = asym; s.adaptive = adaptive;
            s.entropy_used = saved_acc.entropy_rows > 0;
            s.outlier_used = saved_acc.outlier_blocks > 0;
            s.row_log8_scales = use_log8;
            s.lossless = false;
            s.raw_fallback_used = raw_rows_used > 0;
            s.status = KvRotStatus::Ok;
            *stats = s;
        }
        return KvRotStatus::Ok;
    }
    // force_raw path header assembly (duplicated cleanly):
    {
        const uint64_t raw_total = elements * 4ull;
        if (raw_total > 0xffffffffull || payload.size() != raw_total) {
            if (stats) stats->status = KvRotStatus::EncodeLimit;
            return KvRotStatus::EncodeLimit;
        }
        std::vector<uint8_t> header(kKvRotHeaderBytes, 0u);
        std::memcpy(header.data(), kMagic, 4);
        write_u16(header.data() + 4, kKvRotWireVersion);
        uint8_t flags = kFlagLosslessRaw;
        if (cfg.rotate) flags |= kFlagRotate;
        if (asym) flags |= kFlagAsymmetric;
        if (adaptive) flags |= kFlagAdaptive;
        if (cfg.allow_entropy) flags |= kFlagEntropy;
        if (cfg.allow_outlier_split) flags |= kFlagOutlier;
        if (use_log8) flags |= kFlagScaleLog8;
        if (cfg.allow_raw_fallback) flags |= kFlagRowRawAllowed;
        header[6] = flags;
        header[7] = adaptive ? static_cast<uint8_t>((cfg.min_bits & 0xfu) | ((cfg.max_bits & 0xfu) << 4))
                             : static_cast<uint8_t>(cfg.bits & 0xfu);
        write_u16(header.data() + 8, static_cast<uint16_t>(bs));
        write_u16(header.data() + 10, static_cast<uint16_t>(width));
        write_u32(header.data() + 12, rows);
        write_u32(header.data() + 16, static_cast<uint32_t>(total_blocks64));
        write_u32(header.data() + 20, static_cast<uint32_t>(payload.size()));
        wire = header;
        wire.insert(wire.end(), payload.begin(), payload.end());
        uint64_t fh = kFnvOffset;
        for (size_t i = 0; i < 24; ++i) { fh ^= wire[i]; fh *= kFnvPrime; }
        for (uint8_t b : payload) { fh ^= b; fh *= kFnvPrime; }
        write_u64(wire.data() + 24, fh);
        uint8_t dig[32];
        sha256_buf(wire.data(), wire.size(), dig);
        wire.insert(wire.end(), dig, dig + 32);
        if (wire.size() > cfg.max_wire_bytes) {
            wire.clear();
            if (stats) stats->status = KvRotStatus::EncodeLimit;
            return KvRotStatus::EncodeLimit;
        }
        if (stats) {
            KvRotStats s;
            s.rows = rows; s.width = width; s.block_size = bs;
            s.blocks_per_row = bpr; s.total_blocks = static_cast<uint32_t>(total_blocks64);
            s.elements = elements; s.coded_values = static_cast<uint64_t>(rows) * bpr * bs;
            s.raw_bytes = elements * 4ull;
            s.payload_bytes = payload.size();
            s.wire_bytes = wire.size();
            s.metadata_bytes = s.wire_bytes;
            s.raw_rows = rows;
            s.compression_ratio = s.raw_bytes ? double(s.raw_bytes) / double(s.wire_bytes) : 1.0;
            s.memory_ratio = s.raw_bytes ? double(s.wire_bytes) / double(s.raw_bytes) : 1.0;
            s.bits_per_value = double(s.wire_bytes) * 8.0 / double(elements);
            s.rotated = cfg.rotate; s.asymmetric = asym; s.adaptive = adaptive;
            s.row_log8_scales = use_log8;
            s.lossless = true; s.raw_fallback_used = true;
            s.status = KvRotStatus::Ok;
            *stats = s;
        }
        return KvRotStatus::Ok;
    }
}

// ============================================================================
// Decoder internals
// ============================================================================

namespace {

bool rle_decode(const uint8_t * p, size_t len, size_t & pos, size_t n_codes,
                std::vector<uint8_t> & codes) {
    uint32_t run_count = 0;
    if (!get_varint(p, len, pos, run_count)) return false;
    if (run_count == 0u || run_count > n_codes) return false;
    codes.clear();
    codes.reserve(n_codes);
    uint64_t total = 0;
    int prev_sym = -1;
    for (uint32_t r = 0; r < run_count; ++r) {
        if (pos >= len) return false;
        const uint8_t sym = p[pos++];
        if (static_cast<int>(sym) == prev_sym) return false;
        uint32_t run_len = 0;
        if (!get_varint(p, len, pos, run_len)) return false;
        if (run_len == 0u) return false;
        if (total + run_len > n_codes) return false;
        codes.insert(codes.end(), run_len, sym);
        total += run_len;
        prev_sym = static_cast<int>(sym);
    }
    return total == n_codes && codes.size() == n_codes;
}

bool huffman_decode(const uint8_t * p, size_t len, size_t & pos, size_t n_codes,
                    std::vector<uint8_t> & codes) {
    if (pos + 2 > len) return false;
    const uint16_t nsym = get_u16(p + pos);
    pos += 2;
    if (nsym == 0u || nsym > 256u) return false;
    if (pos + static_cast<size_t>(nsym) * 2u > len) return false;
    uint8_t syms[256];
    uint8_t lens[256];
    uint32_t counts[25] = {};
    for (uint16_t i = 0; i < nsym; ++i) {
        const uint8_t s = p[pos++];
        const uint8_t l = p[pos++];
        if (i > 0 && s <= syms[i - 1]) return false;
        if (l > 24u) return false;
        syms[i] = s;
        lens[i] = l;
        ++counts[l];
    }
    if (nsym == 1u) {
        if (lens[0] != 0u) return false;
        if (counts[0] != 1u) return false;
        codes.assign(n_codes, syms[0]);
        return true;
    }
    if (counts[0] != 0u) return false;
    uint64_t kraft = 0;
    for (int l = 1; l <= 24; ++l) {
        if (counts[l] == 0u) continue;
        if (counts[l] > (1u << l)) return false;
        kraft += static_cast<uint64_t>(counts[l]) << (24 - l);
    }
    if (kraft != (1ull << 24)) return false; // complete canonical code required
    // Order symbols by (length, symbol).
    struct SL { uint8_t l; uint8_t s; };
    std::vector<SL> ord;
    ord.reserve(nsym);
    for (uint16_t i = 0; i < nsym; ++i) ord.push_back({lens[i], syms[i]});
    std::sort(ord.begin(), ord.end(), [](const SL & a, const SL & b) {
        if (a.l != b.l) return a.l < b.l;
        return a.s < b.s;
    });
    uint32_t firstcode[25] = {};
    uint32_t firstsym[25] = {};
    uint32_t code = 0;
    uint32_t idx = 0;
    uint32_t ccount[25] = {};
    for (const SL & sl : ord) ++ccount[sl.l];
    for (int l = 1; l <= 24; ++l) {
        code <<= 1;
        firstcode[l] = code;
        firstsym[l] = idx;
        code += ccount[l];
        idx += ccount[l];
    }
    codes.clear();
    codes.reserve(n_codes);
    size_t bitpos = 0;
    const size_t avail_bytes = len - pos;
    auto read_bit = [&](uint32_t & bit) -> bool {
        if (bitpos >= avail_bytes * 8u) return false;
        bit = (p[pos + (bitpos >> 3)] >> (bitpos & 7u)) & 1u;
        ++bitpos;
        return true;
    };
    for (size_t n = 0; n < n_codes; ++n) {
        uint32_t val = 0;
        bool found = false;
        for (int l = 1; l <= 24; ++l) {
            uint32_t bit = 0;
            if (!read_bit(bit)) return false;
            val = (val << 1) | bit;
            if (ccount[l] != 0u && val >= firstcode[l] &&
                (val - firstcode[l]) < ccount[l]) {
                const uint32_t index = firstsym[l] + (val - firstcode[l]);
                if (index >= ord.size()) return false;
                codes.push_back(ord[index].s);
                found = true;
                break;
            }
        }
        if (!found) return false;
    }
    const size_t used = (bitpos + 7u) / 8u;
    if (used > avail_bytes) return false;
    for (size_t bit = bitpos; bit < used * 8u; ++bit) {
        if (((p[pos + (bit >> 3)] >> (bit & 7u)) & 1u) != 0u) return false;
    }
    pos += used;
    return codes.size() == n_codes;
}

bool parse_entropy_row(const uint8_t * p, size_t len, size_t & pos, size_t n_codes,
                       std::vector<uint8_t> & codes, int & method_out) {
    if (pos >= len) return false;
    const uint8_t method = p[pos++];
    if (method == 0u) {
        method_out = 0;
        return rle_decode(p, len, pos, n_codes, codes);
    }
    if (method == 1u) {
        method_out = 1;
        return huffman_decode(p, len, pos, n_codes, codes);
    }
    return false;
}

} // namespace

// ============================================================================
// Decode
// ============================================================================

KvRotStatus kv_rot_decode(const uint8_t * wire, size_t wire_len,
                          std::vector<float> & out,
                          uint32_t * out_rows, uint32_t * out_width,
                          KvRotStats * stats, const KvRotLimits & limits) {
    out.clear();
    if (stats) *stats = KvRotStats{};
    std::string why;
    if (!kv_rot_limits_valid(limits, &why)) {
        if (stats) stats->status = KvRotStatus::InvalidArgument;
        return KvRotStatus::InvalidArgument;
    }
    if (!wire) {
        if (stats) stats->status = KvRotStatus::InvalidArgument;
        return KvRotStatus::InvalidArgument;
    }
    if (wire_len < kKvRotHeaderBytes + kKvRotTrailerBytes) {
        if (stats) stats->status = KvRotStatus::TruncatedWire;
        return KvRotStatus::TruncatedWire;
    }
    if (std::memcmp(wire, kMagic, 4) != 0) {
        if (stats) stats->status = KvRotStatus::BadMagic;
        return KvRotStatus::BadMagic;
    }
    const uint16_t version = get_u16(wire + 4);
    if (version != kKvRotWireVersion) {
        if (stats) stats->status = KvRotStatus::UnsupportedVersion;
        return KvRotStatus::UnsupportedVersion;
    }
    const uint8_t flags = wire[6];
    const uint8_t bits_field = wire[7];
    const bool rotate = (flags & kFlagRotate) != 0;
    const bool asym = (flags & kFlagAsymmetric) != 0;
    const bool adaptive = (flags & kFlagAdaptive) != 0;
    const bool lossless_raw = (flags & kFlagLosslessRaw) != 0;
    const bool entropy_allowed = (flags & kFlagEntropy) != 0;
    const bool outlier_allowed = (flags & kFlagOutlier) != 0;
    const bool scale_log8 = (flags & kFlagScaleLog8) != 0;
    const bool row_raw_allowed = (flags & kFlagRowRawAllowed) != 0;
    const uint16_t bs = get_u16(wire + 8);
    const uint16_t width = get_u16(wire + 10);
    const uint32_t rows = get_u32(wire + 12);
    const uint32_t total_blocks_hdr = get_u32(wire + 16);
    const uint32_t payload_bytes = get_u32(wire + 20);
    if (bs < 1u || bs > kKvRotMaxBlockSize) {
        if (stats) stats->status = KvRotStatus::MalformedHeader;
        return KvRotStatus::MalformedHeader;
    }
    if (rotate && (bs < 2u || !is_pow2(bs))) {
        if (stats) stats->status = KvRotStatus::MalformedHeader;
        return KvRotStatus::MalformedHeader;
    }
    if (width == 0u) {
        if (stats) stats->status = KvRotStatus::MalformedHeader;
        return KvRotStatus::MalformedHeader;
    }
    if (rows == 0u || rows > limits.max_rows || rows > kKvRotMaxRows) {
        if (stats) stats->status = KvRotStatus::MalformedHeader;
        return KvRotStatus::MalformedHeader;
    }
    if (width > limits.max_width) {
        if (stats) stats->status = KvRotStatus::DecodeLimit;
        return KvRotStatus::DecodeLimit;
    }
    uint8_t fixed_bits = 0;
    uint8_t min_bits = kKvRotMinBits;
    uint8_t max_bits = kKvRotMaxBits;
    if (adaptive) {
        min_bits = bits_field & 0xfu;
        max_bits = (bits_field >> 4) & 0xfu;
        if (min_bits < kKvRotMinBits || max_bits > kKvRotMaxBits || min_bits > max_bits) {
            if (stats) stats->status = KvRotStatus::MalformedHeader;
            return KvRotStatus::MalformedHeader;
        }
    } else {
        // Fixed header byte must have zero high nibble.
        fixed_bits = bits_field & 0xfu;
        if ((bits_field >> 4) != 0u || fixed_bits < kKvRotMinBits || fixed_bits > kKvRotMaxBits) {
            if (stats) stats->status = KvRotStatus::MalformedHeader;
            return KvRotStatus::MalformedHeader;
        }
    }
    if (scale_log8 && asym) {
        if (stats) stats->status = KvRotStatus::MalformedHeader;
        return KvRotStatus::MalformedHeader;
    }
    const uint64_t bpr64 = (static_cast<uint64_t>(width) + bs - 1u) / bs;
    const uint64_t total_blocks64 = static_cast<uint64_t>(rows) * bpr64;
    if (bpr64 == 0u || bpr64 > 0xffffffffull || total_blocks64 > 0xffffffffull ||
        total_blocks64 != total_blocks_hdr || total_blocks64 > limits.max_blocks) {
        if (stats) stats->status = KvRotStatus::MalformedHeader;
        return KvRotStatus::MalformedHeader;
    }
    const uint64_t elements = static_cast<uint64_t>(rows) * static_cast<uint64_t>(width);
    if (elements > limits.max_elements || elements > kKvRotHardMaxElements) {
        if (stats) stats->status = KvRotStatus::DecodeLimit;
        return KvRotStatus::DecodeLimit;
    }
    const uint64_t expected_len = static_cast<uint64_t>(kKvRotHeaderBytes) + payload_bytes + kKvRotTrailerBytes;
    if (wire_len < expected_len) {
        if (stats) stats->status = KvRotStatus::TruncatedWire;
        return KvRotStatus::TruncatedWire;
    }
    if (wire_len > expected_len) {
        if (stats) stats->status = KvRotStatus::TrailingData;
        return KvRotStatus::TrailingData;
    }
    if (wire_len > limits.max_wire_bytes) {
        if (stats) stats->status = KvRotStatus::DecodeLimit;
        return KvRotStatus::DecodeLimit;
    }
    // Header checksum over header[0..24) then payload.
    {
        uint64_t fh = kFnvOffset;
        for (size_t i = 0; i < 24; ++i) { fh ^= wire[i]; fh *= kFnvPrime; }
        for (uint64_t i = 0; i < payload_bytes; ++i) {
            fh ^= wire[kKvRotHeaderBytes + static_cast<size_t>(i)];
            fh *= kFnvPrime;
        }
        if (fh != get_u64(wire + 24)) {
            if (stats) stats->status = KvRotStatus::ChecksumMismatch;
            return KvRotStatus::ChecksumMismatch;
        }
    }
    // SHA-256 over header[0..32) then payload.
    {
        uint8_t dig[32];
        sha256_buf(wire, static_cast<size_t>(kKvRotHeaderBytes) + payload_bytes, dig);
        if (std::memcmp(dig, wire + kKvRotHeaderBytes + payload_bytes, 32) != 0) {
            if (stats) stats->status = KvRotStatus::DigestMismatch;
            return KvRotStatus::DigestMismatch;
        }
    }

    KvRotStats st;
    st.rows = rows; st.width = width; st.block_size = bs;
    st.blocks_per_row = static_cast<uint32_t>(bpr64);
    st.total_blocks = total_blocks_hdr;
    st.elements = elements;
    st.coded_values = static_cast<uint64_t>(total_blocks64) * bs;
    st.raw_bytes = elements * 4ull;
    st.payload_bytes = payload_bytes;
    st.wire_bytes = wire_len;
    st.rotated = rotate; st.asymmetric = asym; st.adaptive = adaptive;
    st.row_log8_scales = scale_log8;

    const uint8_t * payload = wire + kKvRotHeaderBytes;
    if (lossless_raw) {
        if (payload_bytes != elements * 4ull) {
            if (stats) stats->status = KvRotStatus::MalformedPayload;
            return KvRotStatus::MalformedPayload;
        }
        out.reserve(static_cast<size_t>(elements));
        for (uint64_t i = 0; i < elements; ++i) {
            const float f = get_f32(payload + static_cast<size_t>(i) * 4u);
            if (!std::isfinite(f)) {
                if (stats) stats->status = KvRotStatus::MalformedPayload;
                return KvRotStatus::MalformedPayload;
            }
            out.push_back(f);
        }
        st.lossless = true;
        st.raw_fallback_used = true;
        st.raw_rows = rows;
        st.metadata_bytes = st.wire_bytes;
        st.compression_ratio = st.raw_bytes ? double(st.raw_bytes) / double(st.wire_bytes) : 1.0;
        st.memory_ratio = st.raw_bytes ? double(st.wire_bytes) / double(st.raw_bytes) : 1.0;
        st.bits_per_value = double(st.wire_bytes) * 8.0 / double(elements);
        st.status = KvRotStatus::Ok;
        if (out_rows) *out_rows = rows;
        if (out_width) *out_width = width;
        if (stats) *stats = st;
        return KvRotStatus::Ok;
    }

    const uint32_t bpr = static_cast<uint32_t>(bpr64);
    out.reserve(static_cast<size_t>(elements));
    size_t pos = 0;
    auto need = [&](size_t n) -> bool {
        return n <= payload_bytes && pos <= payload_bytes - n;
    };

    for (uint32_t r = 0; r < rows; ++r) {
        if (!need(1)) {
            if (stats) stats->status = KvRotStatus::MalformedPayload;
            return KvRotStatus::MalformedPayload;
        }
        const uint8_t row_tag = payload[pos++];
        if ((row_tag & ~(kRowRaw | kRowEntropy | kRowOutlier)) != 0u) {
            if (stats) stats->status = KvRotStatus::NonCanonical;
            return KvRotStatus::NonCanonical;
        }
        const bool row_raw = (row_tag & kRowRaw) != 0u;
        const bool row_ent = (row_tag & kRowEntropy) != 0u;
        const bool row_out = (row_tag & kRowOutlier) != 0u;
        if (row_raw) {
            if (row_ent || row_out || !row_raw_allowed) {
                if (stats) stats->status = KvRotStatus::MalformedPayload;
                return KvRotStatus::MalformedPayload;
            }
            if (!need(static_cast<size_t>(width) * 4u)) {
                if (stats) stats->status = KvRotStatus::MalformedPayload;
                return KvRotStatus::MalformedPayload;
            }
            for (uint32_t j = 0; j < width; ++j) {
                const float f = get_f32(payload + pos + static_cast<size_t>(j) * 4u);
                if (!std::isfinite(f)) {
                    if (stats) stats->status = KvRotStatus::MalformedPayload;
                    return KvRotStatus::MalformedPayload;
                }
                out.push_back(f);
            }
            pos += static_cast<size_t>(width) * 4u;
            ++st.raw_rows;
            continue;
        }
        if (row_ent && !entropy_allowed) {
            if (stats) stats->status = KvRotStatus::MalformedPayload;
            return KvRotStatus::MalformedPayload;
        }
        if (row_out && !outlier_allowed) {
            if (stats) stats->status = KvRotStatus::MalformedPayload;
            return KvRotStatus::MalformedPayload;
        }
        std::vector<int> bits(bpr, static_cast<int>(fixed_bits));
        if (adaptive) {
            const size_t map_bytes = (static_cast<size_t>(bpr) * 3u + 7u) / 8u;
            if (!need(map_bytes)) {
                if (stats) stats->status = KvRotStatus::MalformedPayload;
                return KvRotStatus::MalformedPayload;
            }
            BitReader mr;
            mr.p = payload + pos;
            mr.len = map_bytes;
            for (uint32_t bi = 0; bi < bpr; ++bi) {
                const uint32_t v = mr.read_lsb(3);
                if (!mr.ok || v > 6u) {
                    if (stats) stats->status = KvRotStatus::NonCanonical;
                    return KvRotStatus::NonCanonical;
                }
                const int b = static_cast<int>(v + 2u);
                if (b < min_bits || b > max_bits) {
                    if (stats) stats->status = KvRotStatus::NonCanonical;
                    return KvRotStatus::NonCanonical;
                }
                bits[bi] = b;
            }
            size_t consumed = 0;
            if (!mr.finish_zero_pad(consumed) || consumed != map_bytes) {
                if (stats) stats->status = KvRotStatus::NonCanonical;
                return KvRotStatus::NonCanonical;
            }
            pos += map_bytes;
            st.metadata_bytes += map_bytes;
        }
        // Scales.
        std::vector<double> scale(bpr, 0.0), offset(bpr, 0.0);
        if (scale_log8) {
            if (!need(4u + static_cast<size_t>(bpr))) {
                if (stats) stats->status = KvRotStatus::MalformedPayload;
                return KvRotStatus::MalformedPayload;
            }
            const uint16_t min_h = get_u16(payload + pos);
            const uint16_t span_h = get_u16(payload + pos + 2);
            pos += 4;
            if ((min_h & 0x8000u) != 0u || (span_h & 0x8000u) != 0u ||
                (min_h & 0x7c00u) == 0x7c00u || (span_h & 0x7c00u) == 0x7c00u) {
                if (stats) stats->status = KvRotStatus::MalformedPayload;
                return KvRotStatus::MalformedPayload;
            }
            const double min_val = f16_bits_to_double(min_h);
            const double span_val = f16_bits_to_double(span_h);
            if (!std::isfinite(min_val) || !std::isfinite(span_val) || min_val < 0.0 || span_val < 0.0) {
                if (stats) stats->status = KvRotStatus::MalformedPayload;
                return KvRotStatus::MalformedPayload;
            }
            for (uint32_t bi = 0; bi < bpr; ++bi) {
                const uint8_t q = payload[pos + bi];
                if ((span_val == 0.0 || min_val == 0.0) && q != 0u) {
                    if (stats) stats->status = KvRotStatus::NonCanonical;
                    return KvRotStatus::NonCanonical;
                }
                double sc = 0.0;
                if (min_val > 0.0 && span_val > 0.0) {
                    sc = min_val * std::exp2(static_cast<double>(q) * span_val / 255.0);
                } else if (min_val > 0.0) {
                    sc = min_val;
                }
                if (!std::isfinite(sc) || sc < 0.0) {
                    if (stats) stats->status = KvRotStatus::MalformedPayload;
                    return KvRotStatus::MalformedPayload;
                }
                scale[bi] = sc;
                offset[bi] = 0.0;
            }
            pos += bpr;
            st.scale_bytes += 4u + bpr;
        } else {
            const size_t nscales = static_cast<size_t>(bpr) * (asym ? 2u : 1u);
            if (!need(nscales * 2u)) {
                if (stats) stats->status = KvRotStatus::MalformedPayload;
                return KvRotStatus::MalformedPayload;
            }
            for (uint32_t bi = 0; bi < bpr; ++bi) {
                const uint16_t h = get_u16(payload + pos + static_cast<size_t>(bi) * 2u);
                if ((h & 0x8000u) != 0u || (h & 0x7c00u) == 0x7c00u) {
                    if (stats) stats->status = KvRotStatus::MalformedPayload;
                    return KvRotStatus::MalformedPayload;
                }
                const double v = f16_bits_to_double(h);
                if (!std::isfinite(v) || v < 0.0) {
                    if (stats) stats->status = KvRotStatus::MalformedPayload;
                    return KvRotStatus::MalformedPayload;
                }
                scale[bi] = v;
            }
            pos += static_cast<size_t>(bpr) * 2u;
            if (asym) {
                for (uint32_t bi = 0; bi < bpr; ++bi) {
                    const uint16_t h = get_u16(payload + pos + static_cast<size_t>(bi) * 2u);
                    if ((h & 0x7c00u) == 0x7c00u) {
                        if (stats) stats->status = KvRotStatus::MalformedPayload;
                        return KvRotStatus::MalformedPayload;
                    }
                    const double v = f16_bits_to_double(h);
                    if (!std::isfinite(v)) {
                        if (stats) stats->status = KvRotStatus::MalformedPayload;
                        return KvRotStatus::MalformedPayload;
                    }
                    offset[bi] = v;
                }
                pos += static_cast<size_t>(bpr) * 2u;
            }
            st.scale_bytes += nscales * 2u;
        }
        // Outlier metadata.
        std::vector<int> outlier_idx(bpr, -1);
        std::vector<float> outlier_val(bpr, 0.0f);
        if (row_out) {
            const size_t flag_bytes = (static_cast<size_t>(bpr) + 7u) / 8u;
            if (!need(flag_bytes)) {
                if (stats) stats->status = KvRotStatus::MalformedPayload;
                return KvRotStatus::MalformedPayload;
            }
            std::vector<uint8_t> flags(payload + pos, payload + pos + flag_bytes);
            const size_t extra_bits = flag_bytes * 8u - static_cast<size_t>(bpr);
            if (extra_bits > 0u) {
                const uint8_t mask = static_cast<uint8_t>(0xffu << (8u - extra_bits));
                if ((flags.back() & mask) != 0u) {
                    if (stats) stats->status = KvRotStatus::NonCanonical;
                    return KvRotStatus::NonCanonical;
                }
            }
            pos += flag_bytes;
            st.metadata_bytes += flag_bytes;
            for (uint32_t bi = 0; bi < bpr; ++bi) {
                const bool set = ((flags[bi >> 3] >> (bi & 7u)) & 1u) != 0u;
                if (!set) continue;
                if (bs > 256u) {
                    if (stats) stats->status = KvRotStatus::MalformedPayload;
                    return KvRotStatus::MalformedPayload;
                }
                if (!need(5)) {
                    if (stats) stats->status = KvRotStatus::MalformedPayload;
                    return KvRotStatus::MalformedPayload;
                }
                const uint8_t idx = payload[pos++];
                if (idx >= bs) {
                    if (stats) stats->status = KvRotStatus::MalformedPayload;
                    return KvRotStatus::MalformedPayload;
                }
                const float v = get_f32(payload + pos);
                pos += 4;
                if (!std::isfinite(v)) {
                    if (stats) stats->status = KvRotStatus::MalformedPayload;
                    return KvRotStatus::MalformedPayload;
                }
                outlier_idx[bi] = static_cast<int>(idx);
                outlier_val[bi] = v;
                ++st.outlier_blocks;
            }
            st.metadata_bytes += static_cast<size_t>(st.outlier_blocks) * 5u;
        }
        // Codes.
        const size_t n_codes = static_cast<size_t>(bpr) * bs;
        std::vector<uint8_t> codes;
        if (row_ent) {
            const size_t before = pos;
            int method = -1;
            if (!parse_entropy_row(payload, payload_bytes, pos, n_codes, codes, method)) {
                if (stats) stats->status = KvRotStatus::MalformedPayload;
                return KvRotStatus::MalformedPayload;
            }
            const size_t used = pos - before;
            st.code_bytes += used;
            ++st.entropy_rows;
            if (method == 0) ++st.rle_rows;
            else ++st.huffman_rows;
        } else {
            uint64_t total_bits = 0;
            for (uint32_t bi = 0; bi < bpr; ++bi)
                total_bits += static_cast<uint64_t>(bs) * static_cast<uint64_t>(bits[bi]);
            const size_t code_bytes = static_cast<size_t>((total_bits + 7ull) / 8ull);
            if (!need(code_bytes)) {
                if (stats) stats->status = KvRotStatus::MalformedPayload;
                return KvRotStatus::MalformedPayload;
            }
            BitReader br;
            br.p = payload + pos;
            br.len = code_bytes;
            codes.reserve(n_codes);
            for (uint32_t bi = 0; bi < bpr; ++bi) {
                const int bcnt = bits[bi];
                const int qmax_sym = (1 << (bcnt - 1)) - 1;
                const int qmax_asym = (1 << bcnt) - 1;
                for (uint32_t j = 0; j < bs; ++j) {
                    const uint32_t c = br.read_lsb(bcnt);
                    if (!br.ok) {
                        if (stats) stats->status = KvRotStatus::MalformedPayload;
                        return KvRotStatus::MalformedPayload;
                    }
                    if (asym) {
                        if (static_cast<int>(c) > qmax_asym) {
                            if (stats) stats->status = KvRotStatus::NonCanonical;
                            return KvRotStatus::NonCanonical;
                        }
                    } else {
                        if (static_cast<int>(c) > 2 * qmax_sym) {
                            if (stats) stats->status = KvRotStatus::NonCanonical;
                            return KvRotStatus::NonCanonical;
                        }
                    }
                    codes.push_back(static_cast<uint8_t>(c));
                }
            }
            size_t consumed = 0;
            if (!br.finish_zero_pad(consumed) || consumed != code_bytes) {
                if (stats) stats->status = KvRotStatus::NonCanonical;
                return KvRotStatus::NonCanonical;
            }
            pos += code_bytes;
            st.code_bytes += code_bytes;
            st.code_bits_total = static_cast<uint32_t>(std::min<uint64_t>(total_bits, 0xffffffffull));
        }
        // Validate code ranges for entropy rows and reconstruct.
        std::vector<double> coeff(bs, 0.0);
        for (uint32_t bi = 0; bi < bpr; ++bi) {
            const int bcnt = bits[bi];
            const int qmax_sym = (1 << (bcnt - 1)) - 1;
            const int qmax_asym = (1 << bcnt) - 1;
            const bool has_out = outlier_idx[bi] >= 0;
            for (uint32_t j = 0; j < bs; ++j) {
                const uint8_t c = codes[static_cast<size_t>(bi) * bs + j];
                if (asym) {
                    if (static_cast<int>(c) > qmax_asym) {
                        if (stats) stats->status = KvRotStatus::NonCanonical;
                        return KvRotStatus::NonCanonical;
                    }
                } else {
                    if (static_cast<int>(c) > 2 * qmax_sym) {
                        if (stats) stats->status = KvRotStatus::NonCanonical;
                        return KvRotStatus::NonCanonical;
                    }
                }
                double v = 0.0;
                if (has_out && static_cast<int>(j) == outlier_idx[bi]) {
                    v = static_cast<double>(outlier_val[bi]);
                } else if (asym) {
                    if (scale[bi] == 0.0 && c != 0u) {
                        if (stats) stats->status = KvRotStatus::NonCanonical;
                        return KvRotStatus::NonCanonical;
                    }
                    v = offset[bi] + static_cast<double>(c) * scale[bi];
                } else {
                    const int q = static_cast<int>(c) - qmax_sym;
                    if (scale[bi] == 0.0 && q != 0) {
                        if (stats) stats->status = KvRotStatus::NonCanonical;
                        return KvRotStatus::NonCanonical;
                    }
                    v = static_cast<double>(q) * scale[bi];
                }
                coeff[j] = v;
            }
            ++st.bits_histogram[bcnt];
            if (st.bits_used_min == 0 || static_cast<uint32_t>(bcnt) < st.bits_used_min)
                st.bits_used_min = static_cast<uint32_t>(bcnt);
            if (static_cast<uint32_t>(bcnt) > st.bits_used_max)
                st.bits_used_max = static_cast<uint32_t>(bcnt);
            if (rotate) fwht_norm(coeff);
            const uint32_t base = bi * bs;
            const uint32_t cnt = (base < width) ? std::min<uint32_t>(bs, width - base) : 0u;
            for (uint32_t j = 0; j < cnt; ++j) out.push_back(static_cast<float>(coeff[j]));
        }
        st.metadata_bytes += 1; // row tag
    }
    if (pos != payload_bytes) {
        if (stats) stats->status = KvRotStatus::TrailingData;
        return KvRotStatus::TrailingData;
    }
    // Total scale bytes already counted; metadata fills remainder.
    st.metadata_bytes = st.wire_bytes >= st.scale_bytes + st.code_bytes
                            ? st.wire_bytes - st.scale_bytes - st.code_bytes : 0;
    st.entropy_used = st.entropy_rows > 0;
    st.outlier_used = st.outlier_blocks > 0;
    st.raw_fallback_used = st.raw_rows > 0;
    st.compression_ratio = st.raw_bytes ? double(st.raw_bytes) / double(st.wire_bytes) : 1.0;
    st.memory_ratio = st.raw_bytes ? double(st.wire_bytes) / double(st.raw_bytes) : 1.0;
    st.bits_per_value = double(st.wire_bytes) * 8.0 / double(elements);
    st.status = KvRotStatus::Ok;
    if (out_rows) *out_rows = rows;
    if (out_width) *out_width = width;
    if (stats) *stats = st;
    return KvRotStatus::Ok;
}

// ============================================================================
// Receipt
// ============================================================================

std::string kv_rot_receipt_canonical(const KvRotReceipt & r) {
    char buf[1024];
    std::snprintf(buf, sizeof(buf),
        "kvrot-receipt/v1|rows=%u|width=%u|block_size=%u|blocks=%u|bits_min=%u|bits_max=%u|"
        "entropy_rows=%u|outlier_blocks=%u|raw_rows=%u|raw_bytes=%llu|payload_bytes=%llu|"
        "wire_bytes=%llu|compression_ratio=%.9f|rel_frobenius_error=%.9f|rot=%d|asym=%d|"
        "adaptive=%d|lossless=%d|log8=%d|wire_sha256=%s",
        r.rows, r.width, r.block_size, r.total_blocks, r.bits_used_min, r.bits_used_max,
        r.entropy_rows, r.outlier_blocks, r.raw_rows,
        static_cast<unsigned long long>(r.raw_bytes),
        static_cast<unsigned long long>(r.payload_bytes),
        static_cast<unsigned long long>(r.wire_bytes),
        r.compression_ratio, r.rel_frobenius_error,
        r.rotated ? 1 : 0, r.asymmetric ? 1 : 0, r.adaptive ? 1 : 0,
        r.lossless ? 1 : 0, r.row_log8_scales ? 1 : 0, r.wire_sha256.c_str());
    return std::string(buf);
}

KvRotReceipt kv_rot_receipt(const std::vector<uint8_t> & wire, const KvRotStats & s) {
    KvRotReceipt r;
    r.rows = s.rows; r.width = s.width; r.block_size = s.block_size;
    r.total_blocks = s.total_blocks;
    r.bits_used_min = s.bits_used_min; r.bits_used_max = s.bits_used_max;
    r.entropy_rows = s.entropy_rows; r.outlier_blocks = s.outlier_blocks;
    r.raw_rows = s.raw_rows;
    r.raw_bytes = s.raw_bytes; r.payload_bytes = s.payload_bytes;
    r.wire_bytes = s.wire_bytes;
    r.compression_ratio = s.compression_ratio;
    r.rel_frobenius_error = s.rel_frobenius_error;
    r.rotated = s.rotated; r.asymmetric = s.asymmetric; r.adaptive = s.adaptive;
    r.lossless = s.lossless; r.row_log8_scales = s.row_log8_scales;
    r.wire_sha256 = kv_rot_sha256_hex(wire.data(), wire.size());
    r.canonical = kv_rot_receipt_canonical(r);
    uint8_t d[32];
    sha256_buf(reinterpret_cast<const uint8_t *>(r.canonical.data()), r.canonical.size(), d);
    r.receipt_sha256 = hex32(d);
    return r;
}

} // namespace kvrotent
} // namespace cyber_llama
