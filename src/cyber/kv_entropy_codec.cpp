// Clean-room deterministic lossless entropy/RLE/bit-level codec for quantized
// KV residuals and coefficients (int32 residuals, int8, int4).
//
// Purely classical CPU code on the C++17 standard library only. Deterministic:
// identical inputs yield bit-identical wire bytes. No quantum/accelerator claim.

#include "cyber_llama/kv_entropy_codec.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <limits>
#include <queue>
#include <utility>

namespace cyber_llama {
namespace kventropy {

namespace {

constexpr uint8_t kMagic[4] = {'K', 'V', 'E', 'N'};
constexpr uint8_t kFlagRowLayout = 1u << 0;
constexpr uint8_t kKnownFlags = kFlagRowLayout;
constexpr uint64_t kFnvOffsetBasis = 14695981039346656037ULL;
constexpr uint64_t kFnvPrime = 1099511628211ULL;
constexpr uint32_t kHardMaxBlocks = 1u << 24;

// -----------------------------------------------------------------------------
// Little-endian scalar helpers
// -----------------------------------------------------------------------------

void write_u16(uint8_t * p, uint16_t v) {
    p[0] = static_cast<uint8_t>(v & 0xFFu);
    p[1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
}

void write_u32(uint8_t * p, uint32_t v) {
    p[0] = static_cast<uint8_t>(v & 0xFFu);
    p[1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
    p[2] = static_cast<uint8_t>((v >> 16) & 0xFFu);
    p[3] = static_cast<uint8_t>((v >> 24) & 0xFFu);
}

void write_u64(uint8_t * p, uint64_t v) {
    for (int i = 0; i < 8; ++i) {
        p[i] = static_cast<uint8_t>((v >> (8 * i)) & 0xFFu);
    }
}

uint16_t read_u16(const uint8_t * p) {
    return static_cast<uint16_t>(p[0]) |
           static_cast<uint16_t>(static_cast<uint16_t>(p[1]) << 8);
}

uint32_t read_u32(const uint8_t * p) {
    return static_cast<uint32_t>(p[0]) |
           (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) |
           (static_cast<uint32_t>(p[3]) << 24);
}

uint64_t read_u64(const uint8_t * p) {
    uint64_t v = 0;
    for (int i = 0; i < 8; ++i) {
        v |= static_cast<uint64_t>(p[i]) << (8 * i);
    }
    return v;
}

void push_u8(std::vector<uint8_t> & b, uint8_t v) { b.push_back(v); }

void push_u32_le(std::vector<uint8_t> & b, uint32_t v) {
    b.push_back(static_cast<uint8_t>(v & 0xFFu));
    b.push_back(static_cast<uint8_t>((v >> 8) & 0xFFu));
    b.push_back(static_cast<uint8_t>((v >> 16) & 0xFFu));
    b.push_back(static_cast<uint8_t>((v >> 24) & 0xFFu));
}

// -----------------------------------------------------------------------------
// Checksum and SHA-256
// -----------------------------------------------------------------------------

uint64_t fnv1a_continue(uint64_t h, const uint8_t * data, size_t len) {
    for (size_t i = 0; i < len; ++i) {
        h ^= static_cast<uint64_t>(data[i]);
        h *= kFnvPrime;
    }
    return h;
}

inline uint32_t rotr32(uint32_t x, int n) {
    return (x >> n) | (x << (32 - n));
}

struct Sha256 {
    uint32_t h[8] = {
        0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u,
    };
    uint64_t total = 0;
    uint8_t buf[64] = {};
    size_t buflen = 0;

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
            0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u,
        };
        uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            w[i] = (static_cast<uint32_t>(p[4 * i]) << 24) |
                   (static_cast<uint32_t>(p[4 * i + 1]) << 16) |
                   (static_cast<uint32_t>(p[4 * i + 2]) << 8) |
                   static_cast<uint32_t>(p[4 * i + 3]);
        }
        for (int i = 16; i < 64; ++i) {
            const uint32_t s0 = rotr32(w[i - 15], 7) ^ rotr32(w[i - 15], 18) ^
                                (w[i - 15] >> 3);
            const uint32_t s1 = rotr32(w[i - 2], 17) ^ rotr32(w[i - 2], 19) ^
                                (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = h[0], b = h[1], c = h[2], d = h[3];
        uint32_t e = h[4], f = h[5], g = h[6], hh = h[7];
        for (int i = 0; i < 64; ++i) {
            const uint32_t S1 = rotr32(e, 6) ^ rotr32(e, 11) ^ rotr32(e, 25);
            const uint32_t ch = (e & f) ^ ((~e) & g);
            const uint32_t t1 = hh + S1 + ch + k[i] + w[i];
            const uint32_t S0 = rotr32(a, 2) ^ rotr32(a, 13) ^ rotr32(a, 22);
            const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t t2 = S0 + maj;
            hh = g;
            g = f;
            f = e;
            e = d + t1;
            d = c;
            c = b;
            b = a;
            a = t1 + t2;
        }
        h[0] += a; h[1] += b; h[2] += c; h[3] += d;
        h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
    }

    void update(const uint8_t * data, size_t len) {
        total += static_cast<uint64_t>(len);
        size_t off = 0;
        if (buflen > 0) {
            const size_t take = std::min(len, 64 - buflen);
            std::memcpy(buf + buflen, data, take);
            buflen += take;
            off += take;
            if (buflen == 64) {
                transform(buf);
                buflen = 0;
            }
        }
        while (off + 64 <= len) {
            transform(data + off);
            off += 64;
        }
        if (off < len) {
            const size_t rem = len - off;
            std::memcpy(buf, data + off, rem);
            buflen = rem;
        }
    }

    void final(uint8_t out[32]) {
        const uint64_t bitlen = total * 8u;
        uint8_t pad[72];
        std::memset(pad, 0, sizeof(pad));
        pad[0] = 0x80u;
        const size_t padlen = (buflen < 56) ? (56 - buflen) : (120 - buflen);
        // Update total-independent bytes: use a copy-free manual transform path.
        size_t rem = padlen;
        size_t p = 0;
        while (rem > 0) {
            const size_t take = std::min(rem, 64 - buflen);
            std::memcpy(buf + buflen, pad + p, take);
            buflen += take;
            p += take;
            rem -= take;
            if (buflen == 64) {
                transform(buf);
                buflen = 0;
            }
        }
        uint8_t lenbuf[8];
        for (int i = 0; i < 8; ++i) {
            lenbuf[i] = static_cast<uint8_t>((bitlen >> (56 - 8 * i)) & 0xFFu);
        }
        const size_t take = std::min<size_t>(8, 64 - buflen);
        std::memcpy(buf + buflen, lenbuf, take);
        buflen += take;
        if (take < 8) {
            transform(buf);
            std::memcpy(buf, lenbuf + take, 8 - take);
            buflen = 8 - take;
        }
        if (buflen == 64) {
            transform(buf);
            buflen = 0;
        }
        // buflen should be 0 here; if not, pad and transform (defensive).
        if (buflen != 0) {
            std::memset(buf + buflen, 0, 64 - buflen);
            transform(buf);
            buflen = 0;
        }
        for (int i = 0; i < 8; ++i) {
            out[4 * i] = static_cast<uint8_t>((h[i] >> 24) & 0xFFu);
            out[4 * i + 1] = static_cast<uint8_t>((h[i] >> 16) & 0xFFu);
            out[4 * i + 2] = static_cast<uint8_t>((h[i] >> 8) & 0xFFu);
            out[4 * i + 3] = static_cast<uint8_t>(h[i] & 0xFFu);
        }
    }
};

std::string hex_of_bytes(const uint8_t * data, size_t len) {
    static const char kHex[] = "0123456789abcdef";
    std::string out;
    out.resize(len * 2);
    for (size_t i = 0; i < len; ++i) {
        out[2 * i] = kHex[(data[i] >> 4) & 0x0Fu];
        out[2 * i + 1] = kHex[data[i] & 0x0Fu];
    }
    return out;
}

// -----------------------------------------------------------------------------
// Signed zigzag mapping and misc helpers
// -----------------------------------------------------------------------------

inline uint32_t zigzag32(int32_t v) {
    const int64_t x = static_cast<int64_t>(v);
    return x >= 0 ? static_cast<uint32_t>(x * 2)
                  : static_cast<uint32_t>(-x * 2 - 1);
}

inline int32_t unzigzag32(uint32_t z) {
    if ((z & 1u) != 0) {
        return static_cast<int32_t>(-static_cast<int64_t>(z >> 1) - 1);
    }
    return static_cast<int32_t>(z >> 1);
}

inline int bit_length_u32(uint32_t v) {
    int n = 0;
    while (v != 0) {
        v >>= 1;
        ++n;
    }
    return n;
}

inline int kind_width_bits(KvEntropyValueKind kind) {
    switch (kind) {
        case KvEntropyValueKind::Residual32: return 32;
        case KvEntropyValueKind::Int8: return 8;
        case KvEntropyValueKind::Int4: return 4;
    }
    return 0;
}

inline bool value_in_kind_range(int32_t v, KvEntropyValueKind kind) {
    switch (kind) {
        case KvEntropyValueKind::Residual32: return true;
        case KvEntropyValueKind::Int8: return v >= -128 && v <= 127;
        case KvEntropyValueKind::Int4: return v >= -8 && v <= 7;
    }
    return false;
}

// -----------------------------------------------------------------------------
// Canonical varint u32 (LEB128, no overlong encodings)
// -----------------------------------------------------------------------------

void push_varint32(std::vector<uint8_t> & out, uint32_t v) {
    while (v >= 0x80u) {
        out.push_back(static_cast<uint8_t>((v & 0x7Fu) | 0x80u));
        v >>= 7;
    }
    out.push_back(static_cast<uint8_t>(v));
}

enum class VarintResult { Ok, Truncated, NonCanonical };

VarintResult read_varint32(const uint8_t * p, size_t len, size_t & pos,
                           uint32_t & out) {
    uint64_t result = 0;
    for (int i = 0; i < 5; ++i) {
        if (pos >= len) return VarintResult::Truncated;
        const uint8_t b = p[pos++];
        if (i == 4) {
            if ((b & 0x80u) != 0) return VarintResult::NonCanonical;
            if ((b & 0x70u) != 0) return VarintResult::NonCanonical;
        }
        const uint64_t chunk = (i == 4) ? static_cast<uint64_t>(b & 0x0Fu)
                                        : static_cast<uint64_t>(b & 0x7Fu);
        result |= chunk << (7 * i);
        if ((b & 0x80u) == 0) {
            if (i > 0 && b == 0) return VarintResult::NonCanonical;
            if (result > 0xFFFFFFFFull) return VarintResult::NonCanonical;
            out = static_cast<uint32_t>(result);
            return VarintResult::Ok;
        }
    }
    return VarintResult::NonCanonical;
}

// -----------------------------------------------------------------------------
// Bit writers / readers (canonical zero padding on flush)
// -----------------------------------------------------------------------------

struct BitWriterLsb {
    std::vector<uint8_t> * out;
    uint64_t buf = 0;
    int nbits = 0;

    explicit BitWriterLsb(std::vector<uint8_t> * o) : out(o) {}

    void write_bits(uint32_t v, int n) {
        if (n <= 0) return;
        const uint64_t mask = (n >= 32) ? 0xFFFFFFFFull
                                        : ((1ull << n) - 1ull);
        buf |= (static_cast<uint64_t>(v) & mask) << nbits;
        nbits += n;
        while (nbits >= 8) {
            out->push_back(static_cast<uint8_t>(buf & 0xFFu));
            buf >>= 8;
            nbits -= 8;
        }
    }

    void write_ones(uint64_t q) {
        while (q > 0) {
            const uint32_t chunk = (q > 32) ? 32u : static_cast<uint32_t>(q);
            const uint32_t bits = (chunk == 32)
                                      ? 0xFFFFFFFFu
                                      : static_cast<uint32_t>((1ull << chunk) - 1ull);
            write_bits(bits, static_cast<int>(chunk));
            q -= chunk;
        }
    }

    void finish() {
        if (nbits > 0) {
            out->push_back(static_cast<uint8_t>(buf & 0xFFu));
            buf = 0;
            nbits = 0;
        }
    }
};

struct BitReaderLsb {
    const uint8_t * data;
    size_t len;
    size_t bitpos = 0;

    BitReaderLsb(const uint8_t * d, size_t l) : data(d), len(l) {}

    bool read_bits(int n, uint32_t & v) {
        if (n <= 0) {
            v = 0;
            return true;
        }
        if (n > 32) return false;
        if (len > (std::numeric_limits<size_t>::max() >> 3)) return false;
        const size_t total_bits = len * 8;
        if (bitpos > total_bits || static_cast<size_t>(n) > total_bits - bitpos) {
            return false;
        }
        uint32_t out = 0;
        int got = 0;
        while (got < n) {
            const size_t bp = bitpos + static_cast<size_t>(got);
            const size_t byte = bp >> 3;
            const int shift = static_cast<int>(bp & 7u);
            const int avail = 8 - shift;
            const int take = std::min(n - got, avail);
            const uint32_t mask = (take == 32)
                                      ? 0xFFFFFFFFu
                                      : ((1u << take) - 1u);
            const uint32_t chunk = (static_cast<uint32_t>(data[byte]) >> shift) & mask;
            out |= chunk << got;
            got += take;
        }
        bitpos += static_cast<size_t>(n);
        v = out;
        return true;
    }

    bool read_bit(uint32_t & b) { return read_bits(1, b); }

    bool at_end_canonical() const {
        const size_t total_bits = len * 8;
        if (bitpos > total_bits) return false;
        const size_t byte = bitpos >> 3;
        const int off = static_cast<int>(bitpos & 7u);
        if (byte < len) {
            if (off == 0) return byte == len;
            const uint8_t mask = static_cast<uint8_t>(0xFFu << off);
            if ((data[byte] & mask) != 0) return false;
            return byte + 1 == len;
        }
        return true;
    }
};

struct BitWriterMsb {
    std::vector<uint8_t> * out;
    uint8_t cur = 0;
    int nbits = 0;

    explicit BitWriterMsb(std::vector<uint8_t> * o) : out(o) {}

    void write_bit(int bit) {
        cur = static_cast<uint8_t>((static_cast<unsigned>(cur) << 1) |
                                   static_cast<unsigned>(bit & 1));
        ++nbits;
        if (nbits == 8) {
            out->push_back(cur);
            cur = 0;
            nbits = 0;
        }
    }

    void write_bits(uint32_t v, int n) {
        for (int i = n - 1; i >= 0; --i) {
            write_bit(static_cast<int>((v >> i) & 1u));
        }
    }

    void finish() {
        if (nbits > 0) {
            cur = static_cast<uint8_t>(static_cast<unsigned>(cur) << (8 - nbits));
            out->push_back(cur);
            cur = 0;
            nbits = 0;
        }
    }
};

struct BitReaderMsb {
    const uint8_t * data;
    size_t len;
    size_t bitpos = 0;

    BitReaderMsb(const uint8_t * d, size_t l) : data(d), len(l) {}

    bool read_bit(int & bit) {
        const size_t total_bits = len * 8;
        if (bitpos >= total_bits) return false;
        bit = static_cast<int>((data[bitpos >> 3] >> (7 - (bitpos & 7u))) & 1u);
        ++bitpos;
        return true;
    }

    bool at_end_canonical() const {
        const size_t total_bits = len * 8;
        if (bitpos > total_bits) return false;
        const size_t byte = bitpos >> 3;
        const int off = static_cast<int>(bitpos & 7u);
        if (byte < len) {
            if (off == 0) return byte == len;
            const int rem = 8 - off;
            const uint8_t mask = static_cast<uint8_t>((1u << rem) - 1u);
            if ((data[byte] & mask) != 0) return false;
            return byte + 1 == len;
        }
        return true;
    }
};

// -----------------------------------------------------------------------------
// Block encoders (two-pass per block; deterministic)
// -----------------------------------------------------------------------------

struct SymbolFreq {
    int32_t value = 0;
    uint32_t count = 0;
};

std::vector<SymbolFreq> collect_symbols(const int32_t * v, size_t n) {
    std::vector<int32_t> sorted(v, v + n);
    std::sort(sorted.begin(), sorted.end());
    std::vector<SymbolFreq> out;
    size_t i = 0;
    while (i < sorted.size()) {
        size_t j = i + 1;
        while (j < sorted.size() && sorted[j] == sorted[i]) ++j;
        SymbolFreq sf;
        sf.value = sorted[i];
        sf.count = static_cast<uint32_t>(j - i);
        out.push_back(sf);
        i = j;
    }
    return out;
}

bool encode_fixed_block(const int32_t * v, size_t n, std::vector<uint8_t> & out) {
    uint32_t max_z = 0;
    for (size_t i = 0; i < n; ++i) {
        const uint32_t z = zigzag32(v[i]);
        if (z > max_z) max_z = z;
    }
    const int bits = bit_length_u32(max_z);
    if (bits > 32) return false;
    out.clear();
    out.push_back(static_cast<uint8_t>(bits));
    BitWriterLsb w(&out);
    for (size_t i = 0; i < n; ++i) {
        w.write_bits(zigzag32(v[i]), bits);
    }
    w.finish();
    return true;
}

bool encode_rle_block(const int32_t * v, size_t n, std::vector<uint8_t> & out) {
    out.clear();
    std::vector<std::pair<int32_t, uint32_t>> runs;
    runs.reserve(n);
    size_t i = 0;
    while (i < n) {
        size_t j = i + 1;
        while (j < n && v[j] == v[i]) ++j;
        runs.emplace_back(v[i], static_cast<uint32_t>(j - i));
        i = j;
    }
    push_varint32(out, static_cast<uint32_t>(runs.size()));
    for (const auto & r : runs) {
        push_varint32(out, zigzag32(r.first));
        push_varint32(out, r.second);
    }
    return true;
}

bool encode_rice_block(const int32_t * v, size_t n, std::vector<uint8_t> & out) {
    std::vector<uint32_t> z;
    z.resize(n);
    for (size_t i = 0; i < n; ++i) z[i] = zigzag32(v[i]);

    uint64_t best_bits = std::numeric_limits<uint64_t>::max();
    int best_k = 0;
    for (int k = 0; k <= 31; ++k) {
        uint64_t bits = 0;
        for (size_t i = 0; i < n; ++i) {
            bits += static_cast<uint64_t>(z[i] >> k) + 1ull + static_cast<uint64_t>(k);
        }
        if (bits < best_bits) {
            best_bits = bits;
            best_k = k;
        }
    }
    out.clear();
    out.push_back(static_cast<uint8_t>(best_k));
    BitWriterLsb w(&out);
    for (size_t i = 0; i < n; ++i) {
        const uint32_t q = z[i] >> best_k;
        w.write_ones(q);
        w.write_bits(0u, 1);
        if (best_k > 0) w.write_bits(z[i], best_k);
    }
    w.finish();
    return true;
}

bool encode_huffman_block(const int32_t * v, size_t n, std::vector<uint8_t> & out) {
    out.clear();
    const std::vector<SymbolFreq> syms = collect_symbols(v, n);
    const size_t alpha = syms.size();
    if (alpha == 0 || alpha > n || alpha > kKvEntropyMaxBlockSize) return false;

    std::vector<uint8_t> lengths(alpha, 0);
    if (alpha > 1) {
        struct HNode {
            uint64_t weight = 0;
            uint32_t order = 0;
            int left = -1;
            int right = -1;
            int symbol = -1;
        };
        std::vector<HNode> nodes;
        nodes.reserve(2 * alpha);
        for (size_t i = 0; i < alpha; ++i) {
            HNode n0;
            n0.weight = syms[i].count;
            n0.order = static_cast<uint32_t>(i);
            n0.symbol = static_cast<int>(i);
            nodes.push_back(n0);
        }
        struct HeapItem {
            uint64_t weight = 0;
            uint32_t order = 0;
            int idx = -1;
        };
        struct HeapCmp {
            bool operator()(const HeapItem & a, const HeapItem & b) const {
                if (a.weight != b.weight) return a.weight > b.weight;
                if (a.order != b.order) return a.order > b.order;
                return a.idx > b.idx;
            }
        };
        std::priority_queue<HeapItem, std::vector<HeapItem>, HeapCmp> pq;
        for (size_t i = 0; i < alpha; ++i) {
            HeapItem it;
            it.weight = nodes[i].weight;
            it.order = nodes[i].order;
            it.idx = static_cast<int>(i);
            pq.push(it);
        }
        uint32_t next_order = static_cast<uint32_t>(alpha);
        while (pq.size() > 1) {
            const HeapItem a = pq.top();
            pq.pop();
            const HeapItem b = pq.top();
            pq.pop();
            HNode parent;
            parent.weight = a.weight + b.weight;
            parent.order = next_order++;
            parent.left = a.idx;
            parent.right = b.idx;
            const int pidx = static_cast<int>(nodes.size());
            nodes.push_back(parent);
            HeapItem it;
            it.weight = parent.weight;
            it.order = parent.order;
            it.idx = pidx;
            pq.push(it);
        }
        const int root = pq.top().idx;
        std::vector<std::pair<int, int>> stack;
        stack.emplace_back(root, 0);
        while (!stack.empty()) {
            const auto top = stack.back();
            stack.pop_back();
            const HNode & nd = nodes[static_cast<size_t>(top.first)];
            if (nd.left < 0 && nd.right < 0) {
                if (top.second <= 0 || top.second > static_cast<int>(kKvEntropyMaxHuffBits)) {
                    return false;
                }
                lengths[static_cast<size_t>(nd.symbol)] =
                    static_cast<uint8_t>(top.second);
            } else {
                if (top.second >= static_cast<int>(kKvEntropyMaxHuffBits)) return false;
                stack.emplace_back(nd.left, top.second + 1);
                stack.emplace_back(nd.right, top.second + 1);
            }
        }
    }

    push_varint32(out, static_cast<uint32_t>(alpha));
    for (size_t i = 0; i < alpha; ++i) {
        push_varint32(out, zigzag32(syms[i].value));
        push_u8(out, lengths[i]);
    }
    if (alpha == 1) return true; // single-symbol canonical code length 0

    uint32_t count[kKvEntropyMaxHuffBits + 1] = {};
    int max_len = 0;
    for (size_t i = 0; i < alpha; ++i) {
        const uint8_t l = lengths[i];
        if (l == 0 || l > kKvEntropyMaxHuffBits) return false;
        count[l]++;
        if (l > max_len) max_len = l;
    }
    int64_t left = 1;
    for (int l = 1; l <= max_len; ++l) {
        left = (left << 1) - static_cast<int64_t>(count[l]);
        if (left < 0) return false;
    }
    if (left != 0) return false;

    uint32_t next_code[kKvEntropyMaxHuffBits + 1] = {};
    uint32_t code = 0;
    for (int l = 1; l <= max_len; ++l) {
        code = (code + count[l - 1]) << 1;
        next_code[l] = code;
    }
    std::vector<uint32_t> codes(alpha, 0);
    for (size_t i = 0; i < alpha; ++i) {
        codes[i] = next_code[lengths[i]]++;
    }

    std::vector<int32_t> sym_values(alpha);
    for (size_t i = 0; i < alpha; ++i) sym_values[i] = syms[i].value;
    BitWriterMsb w(&out);
    for (size_t i = 0; i < n; ++i) {
        const auto it = std::lower_bound(sym_values.begin(), sym_values.end(), v[i]);
        if (it == sym_values.end() || *it != v[i]) return false;
        const size_t idx = static_cast<size_t>(it - sym_values.begin());
        w.write_bits(codes[idx], lengths[idx]);
    }
    w.finish();
    return true;
}

bool encode_block_payload(KvEntropyMode mode, const int32_t * v, size_t n,
                          std::vector<uint8_t> & out) {
    switch (mode) {
        case KvEntropyMode::Fixed: return encode_fixed_block(v, n, out);
        case KvEntropyMode::Huffman: return encode_huffman_block(v, n, out);
        case KvEntropyMode::Rice: return encode_rice_block(v, n, out);
        case KvEntropyMode::Rle: return encode_rle_block(v, n, out);
        case KvEntropyMode::Auto: return false;
    }
    return false;
}

KvEntropyStatus encode_block_selected(const int32_t * v, size_t n,
                                      const KvEntropyConfig & cfg,
                                      std::vector<uint8_t> & selected,
                                      KvEntropyMode & chosen) {
    selected.clear();
    if (cfg.mode != KvEntropyMode::Auto) {
        chosen = cfg.mode;
        if (!encode_block_payload(chosen, v, n, selected)) {
            return KvEntropyStatus::UnsupportedMode;
        }
        return KvEntropyStatus::Ok;
    }
    bool have = false;
    std::vector<uint8_t> best;
    std::vector<uint8_t> cand;
    const bool allowed[4] = {
        cfg.allow_fixed, cfg.allow_huffman, cfg.allow_rice, cfg.allow_rle,
    };
    for (int m = 0; m < 4; ++m) {
        if (!allowed[m]) continue;
        if (!encode_block_payload(static_cast<KvEntropyMode>(m), v, n, cand)) {
            continue;
        }
        // Strict '<' yields deterministic tie-break to lower mode number.
        if (!have || cand.size() < best.size()) {
            best = cand;
            chosen = static_cast<KvEntropyMode>(m);
            have = true;
        }
    }
    if (!have) return KvEntropyStatus::UnsupportedMode;
    selected.swap(best);
    return KvEntropyStatus::Ok;
}

// -----------------------------------------------------------------------------
// Block decoders
// -----------------------------------------------------------------------------

KvEntropyStatus decode_fixed_block(const uint8_t * p, size_t len, size_t n,
                                   KvEntropyValueKind kind,
                                   std::vector<int32_t> & out) {
    if (len < 1) return KvEntropyStatus::MalformedPayload;
    const uint8_t bits = p[0];
    if (static_cast<int>(bits) > kind_width_bits(kind)) {
        return KvEntropyStatus::MalformedPayload;
    }
    const uint64_t expected = (static_cast<uint64_t>(n) * bits + 7ull) >> 3;
    if (static_cast<uint64_t>(len - 1) != expected) {
        return KvEntropyStatus::MalformedPayload;
    }
    BitReaderLsb r(p + 1, len - 1);
    uint32_t max_z = 0;
    for (size_t i = 0; i < n; ++i) {
        uint32_t z = 0;
        if (!r.read_bits(bits, z)) return KvEntropyStatus::MalformedPayload;
        const int32_t v = unzigzag32(z);
        if (!value_in_kind_range(v, kind)) return KvEntropyStatus::DecodeRange;
        if (z > max_z) max_z = z;
        out.push_back(v);
    }
    if (!r.at_end_canonical()) return KvEntropyStatus::NonCanonical;
    if (bit_length_u32(max_z) != static_cast<int>(bits)) {
        return KvEntropyStatus::NonCanonical;
    }
    return KvEntropyStatus::Ok;
}

KvEntropyStatus decode_huffman_block(const uint8_t * p, size_t len, size_t n,
                                     KvEntropyValueKind kind,
                                     std::vector<int32_t> & out) {
    size_t pos = 0;
    uint32_t alpha = 0;
    VarintResult vr = read_varint32(p, len, pos, alpha);
    if (vr != VarintResult::Ok) {
        return vr == VarintResult::Truncated ? KvEntropyStatus::MalformedPayload
                                             : KvEntropyStatus::NonCanonical;
    }
    if (alpha == 0 || alpha > n || alpha > kKvEntropyMaxBlockSize) {
        return KvEntropyStatus::MalformedPayload;
    }
    std::vector<int32_t> sym_values(alpha, 0);
    std::vector<uint8_t> lengths(alpha, 0);
    int32_t prev = 0;
    for (uint32_t i = 0; i < alpha; ++i) {
        uint32_t z = 0;
        vr = read_varint32(p, len, pos, z);
        if (vr != VarintResult::Ok) {
            return vr == VarintResult::Truncated ? KvEntropyStatus::MalformedPayload
                                                 : KvEntropyStatus::NonCanonical;
        }
        const int32_t v = unzigzag32(z);
        if (!value_in_kind_range(v, kind)) return KvEntropyStatus::DecodeRange;
        if (i > 0 && v <= prev) return KvEntropyStatus::NonCanonical;
        prev = v;
        if (pos >= len) return KvEntropyStatus::MalformedPayload;
        const uint8_t l = p[pos++];
        if (alpha == 1) {
            if (l != 0) return KvEntropyStatus::NonCanonical;
        } else {
            if (l == 0 || l > kKvEntropyMaxHuffBits) {
                return KvEntropyStatus::MalformedPayload;
            }
        }
        sym_values[i] = v;
        lengths[i] = l;
    }
    if (alpha == 1) {
        if (pos != len) return KvEntropyStatus::MalformedPayload;
        for (size_t i = 0; i < n; ++i) out.push_back(sym_values[0]);
        return KvEntropyStatus::Ok;
    }

    uint32_t count[kKvEntropyMaxHuffBits + 1] = {};
    int max_len = 0;
    for (uint32_t i = 0; i < alpha; ++i) {
        count[lengths[i]]++;
        if (lengths[i] > max_len) max_len = lengths[i];
    }
    int64_t left = 1;
    for (int l = 1; l <= max_len; ++l) {
        left = (left << 1) - static_cast<int64_t>(count[l]);
        if (left < 0) return KvEntropyStatus::NonCanonical;
    }
    if (left != 0) return KvEntropyStatus::NonCanonical;

    uint32_t first_code[kKvEntropyMaxHuffBits + 1] = {};
    uint32_t first_sym[kKvEntropyMaxHuffBits + 1] = {};
    uint32_t code = 0;
    uint32_t sym_off = 0;
    for (int l = 1; l <= max_len; ++l) {
        code = (code + count[l - 1]) << 1;
        first_code[l] = code;
        first_sym[l] = sym_off;
        sym_off += count[l];
    }
    std::vector<uint32_t> ordered;
    ordered.reserve(alpha);
    for (int l = 1; l <= max_len; ++l) {
        for (uint32_t i = 0; i < alpha; ++i) {
            if (lengths[i] == l) ordered.push_back(i);
        }
    }
    if (ordered.size() != alpha) return KvEntropyStatus::MalformedPayload;

    std::vector<uint8_t> used(alpha, 0);
    BitReaderMsb r(p + pos, len - pos);
    for (size_t i = 0; i < n; ++i) {
        uint32_t c = 0;
        int found = -1;
        for (int l = 1; l <= max_len; ++l) {
            int bit = 0;
            if (!r.read_bit(bit)) return KvEntropyStatus::MalformedPayload;
            c = (c << 1) | static_cast<uint32_t>(bit);
            if (count[l] != 0 && c >= first_code[l] &&
                c - first_code[l] < count[l]) {
                const uint32_t idx_in_ordered =
                    first_sym[l] + (c - first_code[l]);
                found = static_cast<int>(ordered[idx_in_ordered]);
                break;
            }
        }
        if (found < 0) return KvEntropyStatus::MalformedPayload;
        used[static_cast<size_t>(found)] = 1;
        out.push_back(sym_values[static_cast<size_t>(found)]);
    }
    for (uint32_t i = 0; i < alpha; ++i) {
        if (used[i] == 0) return KvEntropyStatus::NonCanonical;
    }
    if (!r.at_end_canonical()) return KvEntropyStatus::NonCanonical;
    return KvEntropyStatus::Ok;
}

KvEntropyStatus decode_rice_block(const uint8_t * p, size_t len, size_t n,
                                  KvEntropyValueKind kind,
                                  std::vector<int32_t> & out) {
    if (len < 1) return KvEntropyStatus::MalformedPayload;
    const uint8_t k = p[0];
    if (k > 31) return KvEntropyStatus::MalformedPayload;
    BitReaderLsb r(p + 1, len - 1);
    const uint64_t max_q = 0xFFFFFFFFull >> k;
    for (size_t i = 0; i < n; ++i) {
        uint64_t q = 0;
        for (;;) {
            uint32_t b = 0;
            if (!r.read_bit(b)) return KvEntropyStatus::MalformedPayload;
            if (b == 0) break;
            ++q;
            if (q > max_q) return KvEntropyStatus::DecodeOverflow;
        }
        uint32_t rem = 0;
        if (k > 0 && !r.read_bits(static_cast<int>(k), rem)) {
            return KvEntropyStatus::MalformedPayload;
        }
        const uint64_t z64 = (q << k) | static_cast<uint64_t>(rem);
        if (z64 > 0xFFFFFFFFull) return KvEntropyStatus::DecodeOverflow;
        const int32_t v = unzigzag32(static_cast<uint32_t>(z64));
        if (!value_in_kind_range(v, kind)) return KvEntropyStatus::DecodeRange;
        out.push_back(v);
    }
    if (!r.at_end_canonical()) return KvEntropyStatus::NonCanonical;
    return KvEntropyStatus::Ok;
}

KvEntropyStatus decode_rle_block(const uint8_t * p, size_t len, size_t n,
                                 KvEntropyValueKind kind,
                                 std::vector<int32_t> & out) {
    size_t pos = 0;
    uint32_t run_count = 0;
    VarintResult vr = read_varint32(p, len, pos, run_count);
    if (vr != VarintResult::Ok) {
        return vr == VarintResult::Truncated ? KvEntropyStatus::MalformedPayload
                                             : KvEntropyStatus::NonCanonical;
    }
    if (run_count == 0 || run_count > n) return KvEntropyStatus::MalformedPayload;
    size_t remaining = n;
    int32_t prev_value = 0;
    for (uint32_t r = 0; r < run_count; ++r) {
        uint32_t z = 0;
        vr = read_varint32(p, len, pos, z);
        if (vr != VarintResult::Ok) {
            return vr == VarintResult::Truncated ? KvEntropyStatus::MalformedPayload
                                                 : KvEntropyStatus::NonCanonical;
        }
        const int32_t v = unzigzag32(z);
        if (!value_in_kind_range(v, kind)) return KvEntropyStatus::DecodeRange;
        if (r > 0 && v == prev_value) return KvEntropyStatus::NonCanonical;
        prev_value = v;
        uint32_t run_len = 0;
        vr = read_varint32(p, len, pos, run_len);
        if (vr != VarintResult::Ok) {
            return vr == VarintResult::Truncated ? KvEntropyStatus::MalformedPayload
                                                 : KvEntropyStatus::NonCanonical;
        }
        if (run_len == 0) return KvEntropyStatus::MalformedPayload;
        if (static_cast<uint64_t>(run_len) > static_cast<uint64_t>(remaining)) {
            return KvEntropyStatus::ExpandedBomb;
        }
        for (uint32_t i = 0; i < run_len; ++i) out.push_back(v);
        remaining -= static_cast<size_t>(run_len);
    }
    if (remaining != 0 || pos != len) return KvEntropyStatus::MalformedPayload;
    return KvEntropyStatus::Ok;
}

KvEntropyStatus decode_block_payload(uint8_t mode, const uint8_t * p, size_t len,
                                     size_t n, KvEntropyValueKind kind,
                                     std::vector<int32_t> & out) {
    switch (mode) {
        case 0: return decode_fixed_block(p, len, n, kind, out);
        case 1: return decode_huffman_block(p, len, n, kind, out);
        case 2: return decode_rice_block(p, len, n, kind, out);
        case 3: return decode_rle_block(p, len, n, kind, out);
        default: return KvEntropyStatus::MalformedPayload;
    }
}

void fill_common_stats(KvEntropyStats & stats, KvEntropyValueKind kind,
                       uint64_t values, uint32_t rows, uint32_t row_width,
                       uint32_t blocks, const uint32_t mode_counts[4],
                       uint32_t modes_used, uint64_t payload_bytes,
                       uint64_t wire_bytes) {
    stats = KvEntropyStats{};
    stats.kind = kind;
    stats.values = values;
    stats.rows = rows;
    stats.row_width = row_width;
    stats.blocks = blocks;
    const uint64_t baseline_bits = static_cast<uint64_t>(kind_width_bits(kind));
    stats.baseline_bytes = (values * baseline_bits + 7ull) >> 3;
    stats.payload_bytes = payload_bytes;
    stats.wire_bytes = wire_bytes;
    stats.modes_used = modes_used;
    for (int i = 0; i < 4; ++i) stats.mode_counts[i] = mode_counts[i];
    stats.memory_ratio = stats.baseline_bytes > 0
                             ? static_cast<double>(wire_bytes) /
                                   static_cast<double>(stats.baseline_bytes)
                             : 0.0;
    stats.compression_ratio = wire_bytes > 0
                                  ? static_cast<double>(stats.baseline_bytes) /
                                        static_cast<double>(wire_bytes)
                                  : 0.0;
    stats.bits_per_value_payload =
        values > 0 ? static_cast<double>(payload_bytes) * 8.0 /
                         static_cast<double>(values)
                   : 0.0;
    stats.status = KvEntropyStatus::Ok;
}

std::string ratio_string(double ratio) {
    if (!(ratio >= 0.0)) return "0.000000";
    char buf[64];
    const uint64_t micro = static_cast<uint64_t>(ratio * 1000000.0 + 0.5);
    std::snprintf(buf, sizeof(buf), "%llu.%06llu",
                  static_cast<unsigned long long>(micro / 1000000ull),
                  static_cast<unsigned long long>(micro % 1000000ull));
    return std::string(buf);
}

} // namespace

// -----------------------------------------------------------------------------
// Public reason / name / config helpers
// -----------------------------------------------------------------------------

const char * kv_entropy_status_reason(KvEntropyStatus status) {
    switch (status) {
        case KvEntropyStatus::Ok: return "OK";
        case KvEntropyStatus::InvalidArgument: return "NODATA:invalid-argument";
        case KvEntropyStatus::InvalidConfig: return "NODATA:invalid-config";
        case KvEntropyStatus::EmptyInput: return "NODATA:empty-input";
        case KvEntropyStatus::ShapeMismatch: return "NODATA:shape-mismatch";
        case KvEntropyStatus::InvalidValue: return "NODATA:invalid-value";
        case KvEntropyStatus::UnsupportedMode: return "NODATA:unsupported-mode";
        case KvEntropyStatus::EncodeLimit: return "NODATA:encode-limit";
        case KvEntropyStatus::TruncatedWire: return "RED:truncated-wire";
        case KvEntropyStatus::BadMagic: return "RED:bad-magic";
        case KvEntropyStatus::UnsupportedVersion: return "RED:unsupported-version";
        case KvEntropyStatus::MalformedHeader: return "RED:malformed-header";
        case KvEntropyStatus::ChecksumMismatch: return "RED:checksum-mismatch";
        case KvEntropyStatus::ShaMismatch: return "RED:sha-mismatch";
        case KvEntropyStatus::MalformedPayload: return "RED:malformed-payload";
        case KvEntropyStatus::NonCanonical: return "RED:non-canonical";
        case KvEntropyStatus::ExpandedBomb: return "RED:expanded-bomb";
        case KvEntropyStatus::DecodeOverflow: return "RED:decode-overflow";
        case KvEntropyStatus::DecodeRange: return "RED:decode-range";
        case KvEntropyStatus::TrailingData: return "RED:trailing-data";
    }
    return "RED:unknown-status";
}

const char * kv_entropy_mode_name(KvEntropyMode mode) {
    switch (mode) {
        case KvEntropyMode::Fixed: return "fixed";
        case KvEntropyMode::Huffman: return "huffman";
        case KvEntropyMode::Rice: return "rice";
        case KvEntropyMode::Rle: return "rle";
        case KvEntropyMode::Auto: return "auto";
    }
    return "unknown";
}

const char * kv_entropy_value_kind_name(KvEntropyValueKind kind) {
    switch (kind) {
        case KvEntropyValueKind::Residual32: return "residual32";
        case KvEntropyValueKind::Int8: return "int8";
        case KvEntropyValueKind::Int4: return "int4";
    }
    return "unknown";
}

uint8_t kv_entropy_kind_baseline_bits(KvEntropyValueKind kind) {
    return static_cast<uint8_t>(kind_width_bits(kind));
}

const char * kv_entropy_execution_class() {
    return "classical-cpu-no-quantum";
}

bool kv_entropy_config_valid(const KvEntropyConfig & cfg, std::string * reason) {
    auto fail = [reason](const char * why) {
        if (reason != nullptr) *reason = std::string("NODATA:") + why;
        return false;
    };
    if (cfg.block_size == 0 || cfg.block_size > kKvEntropyMaxBlockSize) {
        return fail("invalid-block-size");
    }
    const uint8_t m = static_cast<uint8_t>(cfg.mode);
    if (m > static_cast<uint8_t>(KvEntropyMode::Auto)) {
        return fail("invalid-mode");
    }
    if (cfg.mode == KvEntropyMode::Auto &&
        !cfg.allow_fixed && !cfg.allow_huffman && !cfg.allow_rice && !cfg.allow_rle) {
        return fail("no-modes-enabled");
    }
    if (cfg.max_values == 0 || cfg.max_values > kKvEntropyHardMaxValues) {
        return fail("invalid-max-values");
    }
    if (cfg.max_wire_bytes == 0 || cfg.max_wire_bytes > kKvEntropyHardMaxWireBytes) {
        return fail("invalid-max-wire-bytes");
    }
    if (reason != nullptr) reason->clear();
    return true;
}

bool kv_entropy_limits_valid(const KvEntropyLimits & limits, std::string * reason) {
    auto fail = [reason](const char * why) {
        if (reason != nullptr) *reason = std::string("NODATA:") + why;
        return false;
    };
    if (limits.max_values == 0 || limits.max_values > kKvEntropyHardMaxValues) {
        return fail("invalid-max-values");
    }
    if (limits.max_wire_bytes == 0 || limits.max_wire_bytes > kKvEntropyHardMaxWireBytes) {
        return fail("invalid-max-wire-bytes");
    }
    if (limits.max_block_size == 0 || limits.max_block_size > kKvEntropyMaxBlockSize) {
        return fail("invalid-max-block-size");
    }
    if (limits.max_blocks == 0 || limits.max_blocks > kHardMaxBlocks) {
        return fail("invalid-max-blocks");
    }
    if (reason != nullptr) reason->clear();
    return true;
}

uint64_t kv_entropy_fnv1a64(const uint8_t * data, size_t len) {
    return fnv1a_continue(kFnvOffsetBasis, data, len);
}

std::string kv_entropy_sha256_hex(const void * data, size_t len) {
    Sha256 sha;
    if (len > 0) {
        sha.update(static_cast<const uint8_t *>(data), len);
    }
    uint8_t digest[32];
    sha.final(digest);
    return hex_of_bytes(digest, 32);
}

std::string kv_entropy_receipt_canonical(const KvEntropyReceipt & receipt) {
    std::string s = "kv-entropy-receipt/v1";
    s += " version=" + std::to_string(receipt.version);
    s += " kind=" + std::to_string(static_cast<unsigned>(receipt.kind));
    s += " values=" + std::to_string(receipt.values);
    s += " rows=" + std::to_string(receipt.rows);
    s += " row_width=" + std::to_string(receipt.row_width);
    s += " blocks=" + std::to_string(receipt.blocks);
    s += " modes=";
    for (int i = 0; i < 4; ++i) {
        if (i != 0) s += ",";
        s += std::to_string(receipt.mode_counts[i]);
    }
    s += " modes_mask=" + std::to_string(receipt.modes_used);
    s += " baseline_bytes=" + std::to_string(receipt.baseline_bytes);
    s += " payload_bytes=" + std::to_string(receipt.payload_bytes);
    s += " wire_bytes=" + std::to_string(receipt.wire_bytes);
    s += " compression_ratio=" + ratio_string(receipt.compression_ratio);
    s += " sha256=" + receipt.sha256;
    return s;
}

KvEntropyReceipt kv_entropy_receipt(const std::vector<uint8_t> & wire,
                                    const KvEntropyStats & stats) {
    KvEntropyReceipt r;
    r.version = kKvEntropyWireVersion;
    r.kind = stats.kind;
    r.values = stats.values;
    r.rows = stats.rows;
    r.row_width = stats.row_width;
    r.blocks = stats.blocks;
    for (int i = 0; i < 4; ++i) r.mode_counts[i] = stats.mode_counts[i];
    r.modes_used = stats.modes_used;
    r.baseline_bytes = stats.baseline_bytes;
    r.payload_bytes = stats.payload_bytes;
    r.wire_bytes = static_cast<uint64_t>(wire.size());
    r.compression_ratio = stats.compression_ratio;
    r.sha256 = kv_entropy_sha256_hex(wire.empty() ? nullptr : wire.data(),
                                     wire.size());
    r.canonical = kv_entropy_receipt_canonical(r);
    r.receipt_sha256 = kv_entropy_sha256_hex(r.canonical.data(), r.canonical.size());
    return r;
}

// -----------------------------------------------------------------------------
// Streaming / bounded two-pass encoder
// -----------------------------------------------------------------------------

KvEntropyEncoder::KvEntropyEncoder() = default;

KvEntropyStatus KvEntropyEncoder::begin(const KvEntropyConfig & cfg,
                                        KvEntropyValueKind kind) {
    cfg_ = cfg;
    kind_ = kind;
    started_ = false;
    finished_ = false;
    status_ = KvEntropyStatus::Ok;
    total_values_ = 0;
    blocks_ = 0;
    for (int i = 0; i < 4; ++i) mode_counts_[i] = 0;
    modes_used_ = 0;
    pending_.clear();
    payload_.clear();

    if (static_cast<uint8_t>(kind) > static_cast<uint8_t>(KvEntropyValueKind::Int4)) {
        status_ = KvEntropyStatus::InvalidArgument;
        return status_;
    }
    if (!kv_entropy_config_valid(cfg_)) {
        status_ = KvEntropyStatus::InvalidConfig;
        return status_;
    }
    pending_.reserve(cfg_.block_size);
    started_ = true;
    return KvEntropyStatus::Ok;
}

KvEntropyStatus KvEntropyEncoder::flush_block(bool final_block) {
    (void)final_block;
    if (status_ != KvEntropyStatus::Ok) return status_;
    if (pending_.empty()) return KvEntropyStatus::Ok;
    if (blocks_ == std::numeric_limits<uint32_t>::max()) {
        status_ = KvEntropyStatus::EncodeLimit;
        return status_;
    }
    std::vector<uint8_t> enc;
    KvEntropyMode chosen = KvEntropyMode::Fixed;
    KvEntropyStatus st = encode_block_selected(pending_.data(), pending_.size(),
                                               cfg_, enc, chosen);
    if (st != KvEntropyStatus::Ok) {
        status_ = st;
        return status_;
    }
    if (enc.size() > static_cast<size_t>(std::numeric_limits<uint32_t>::max())) {
        status_ = KvEntropyStatus::EncodeLimit;
        return status_;
    }
    const uint64_t new_payload =
        static_cast<uint64_t>(payload_.size()) + kKvEntropyBlockHeaderBytes +
        static_cast<uint64_t>(enc.size());
    const uint64_t new_wire = kKvEntropyHeaderBytes + new_payload +
                              kKvEntropyTrailerBytes;
    if (new_payload > cfg_.max_wire_bytes ||
        new_wire > cfg_.max_wire_bytes ||
        new_wire > kKvEntropyHardMaxWireBytes) {
        status_ = KvEntropyStatus::EncodeLimit;
        return status_;
    }
    const uint8_t mode_byte = static_cast<uint8_t>(chosen);
    payload_.push_back(mode_byte);
    payload_.push_back(0);
    payload_.push_back(0);
    payload_.push_back(0);
    push_u32_le(payload_, static_cast<uint32_t>(enc.size()));
    payload_.insert(payload_.end(), enc.begin(), enc.end());
    ++blocks_;
    ++mode_counts_[static_cast<size_t>(mode_byte)];
    modes_used_ |= (1u << mode_byte);
    pending_.clear();
    return KvEntropyStatus::Ok;
}

KvEntropyStatus KvEntropyEncoder::accept_value(int32_t value) {
    if (status_ != KvEntropyStatus::Ok) return status_;
    if (!started_ || finished_) {
        status_ = KvEntropyStatus::InvalidArgument;
        return status_;
    }
    if (!value_in_kind_range(value, kind_)) {
        status_ = KvEntropyStatus::InvalidValue;
        return status_;
    }
    if (total_values_ >= cfg_.max_values) {
        status_ = KvEntropyStatus::EncodeLimit;
        return status_;
    }
    pending_.push_back(value);
    ++total_values_;
    if (pending_.size() == cfg_.block_size) {
        return flush_block(false);
    }
    return KvEntropyStatus::Ok;
}

KvEntropyStatus KvEntropyEncoder::push(const int32_t * values, size_t n) {
    if (!started_ || finished_) return KvEntropyStatus::InvalidArgument;
    if (status_ != KvEntropyStatus::Ok) return status_;
    if (n == 0) return KvEntropyStatus::Ok;
    if (values == nullptr) {
        status_ = KvEntropyStatus::InvalidArgument;
        return status_;
    }
    if (static_cast<uint64_t>(n) > cfg_.max_values - total_values_) {
        status_ = KvEntropyStatus::EncodeLimit;
        return status_;
    }
    for (size_t i = 0; i < n; ++i) {
        const KvEntropyStatus st = accept_value(values[i]);
        if (st != KvEntropyStatus::Ok) return st;
    }
    return KvEntropyStatus::Ok;
}

KvEntropyStatus KvEntropyEncoder::push_int8(const int8_t * values, size_t n) {
    if (!started_ || finished_) return KvEntropyStatus::InvalidArgument;
    if (status_ != KvEntropyStatus::Ok) return status_;
    if (kind_ != KvEntropyValueKind::Int8) {
        status_ = KvEntropyStatus::InvalidArgument;
        return status_;
    }
    if (n == 0) return KvEntropyStatus::Ok;
    if (values == nullptr) {
        status_ = KvEntropyStatus::InvalidArgument;
        return status_;
    }
    if (static_cast<uint64_t>(n) > cfg_.max_values - total_values_) {
        status_ = KvEntropyStatus::EncodeLimit;
        return status_;
    }
    for (size_t i = 0; i < n; ++i) {
        const KvEntropyStatus st = accept_value(static_cast<int32_t>(values[i]));
        if (st != KvEntropyStatus::Ok) return st;
    }
    return KvEntropyStatus::Ok;
}

KvEntropyStatus KvEntropyEncoder::push_int4(const int8_t * values, size_t n) {
    if (!started_ || finished_) return KvEntropyStatus::InvalidArgument;
    if (status_ != KvEntropyStatus::Ok) return status_;
    if (kind_ != KvEntropyValueKind::Int4) {
        status_ = KvEntropyStatus::InvalidArgument;
        return status_;
    }
    if (n == 0) return KvEntropyStatus::Ok;
    if (values == nullptr) {
        status_ = KvEntropyStatus::InvalidArgument;
        return status_;
    }
    if (static_cast<uint64_t>(n) > cfg_.max_values - total_values_) {
        status_ = KvEntropyStatus::EncodeLimit;
        return status_;
    }
    for (size_t i = 0; i < n; ++i) {
        const int32_t v = static_cast<int32_t>(values[i]);
        if (v < -8 || v > 7) {
            status_ = KvEntropyStatus::InvalidValue;
            return status_;
        }
        const KvEntropyStatus st = accept_value(v);
        if (st != KvEntropyStatus::Ok) return st;
    }
    return KvEntropyStatus::Ok;
}

void KvEntropyEncoder::fill_stats(KvEntropyStats & stats,
                                  uint64_t wire_bytes) const {
    const uint32_t row_width = cfg_.row_width;
    const uint32_t rows = row_width > 0
                              ? static_cast<uint32_t>(total_values_ / row_width)
                              : 0;
    fill_common_stats(stats, kind_, total_values_, rows, row_width, blocks_,
                      mode_counts_, modes_used_,
                      static_cast<uint64_t>(payload_.size()), wire_bytes);
    stats.status = status_;
}

KvEntropyStats KvEntropyEncoder::stats() const {
    KvEntropyStats s;
    const uint64_t wire = kKvEntropyHeaderBytes + payload_.size() +
                          kKvEntropyTrailerBytes;
    fill_stats(s, wire);
    return s;
}

KvEntropyStatus KvEntropyEncoder::finish(std::vector<uint8_t> & wire,
                                         KvEntropyStats * stats) {
    wire.clear();
    if (!started_ || finished_) {
        if (stats != nullptr) {
            *stats = KvEntropyStats{};
            stats->status = KvEntropyStatus::InvalidArgument;
        }
        return KvEntropyStatus::InvalidArgument;
    }
    if (status_ != KvEntropyStatus::Ok) {
        if (stats != nullptr) {
            *stats = KvEntropyStats{};
            stats->status = status_;
        }
        return status_;
    }
    if (!pending_.empty()) {
        const KvEntropyStatus st = flush_block(true);
        if (st != KvEntropyStatus::Ok) {
            if (stats != nullptr) {
                *stats = KvEntropyStats{};
                stats->status = st;
            }
            return st;
        }
    }
    if (total_values_ == 0) {
        status_ = KvEntropyStatus::EmptyInput;
        if (stats != nullptr) {
            *stats = KvEntropyStats{};
            stats->status = status_;
        }
        return status_;
    }
    if (cfg_.row_width > 0 && (total_values_ % cfg_.row_width) != 0) {
        status_ = KvEntropyStatus::ShapeMismatch;
        if (stats != nullptr) {
            *stats = KvEntropyStats{};
            stats->status = status_;
        }
        return status_;
    }
    if (blocks_ == 0 ||
        blocks_ != static_cast<uint32_t>((total_values_ + cfg_.block_size - 1) /
                                         cfg_.block_size)) {
        status_ = KvEntropyStatus::MalformedPayload;
        if (stats != nullptr) {
            *stats = KvEntropyStats{};
            stats->status = status_;
        }
        return status_;
    }

    const uint64_t payload_bytes = static_cast<uint64_t>(payload_.size());
    const uint64_t wire_bytes = kKvEntropyHeaderBytes + payload_bytes +
                                kKvEntropyTrailerBytes;
    if (wire_bytes > cfg_.max_wire_bytes ||
        wire_bytes > kKvEntropyHardMaxWireBytes) {
        status_ = KvEntropyStatus::EncodeLimit;
        if (stats != nullptr) {
            *stats = KvEntropyStats{};
            stats->status = status_;
        }
        return status_;
    }

    std::vector<uint8_t> header(kKvEntropyHeaderBytes, 0);
    std::memcpy(header.data(), kMagic, 4);
    write_u16(header.data() + 4, kKvEntropyWireVersion);
    header[6] = static_cast<uint8_t>(kind_);
    header[7] = (cfg_.row_width > 0) ? kFlagRowLayout : 0u;
    write_u32(header.data() + 8, cfg_.row_width);
    write_u32(header.data() + 12, cfg_.block_size);
    write_u64(header.data() + 16, total_values_);
    write_u32(header.data() + 24, blocks_);
    const uint32_t rows = cfg_.row_width > 0
                              ? static_cast<uint32_t>(total_values_ / cfg_.row_width)
                              : 0u;
    write_u32(header.data() + 28, rows);
    write_u64(header.data() + 32, payload_bytes);
    write_u64(header.data() + 48, 0);
    write_u32(header.data() + 56, modes_used_);
    write_u16(header.data() + 60, static_cast<uint16_t>(kKvEntropyHeaderBytes));
    write_u16(header.data() + 62, 0);

    uint64_t csum = fnv1a_continue(kFnvOffsetBasis, header.data(), 40);
    csum = fnv1a_continue(csum, header.data() + 48, 16);
    csum = fnv1a_continue(csum, payload_.empty() ? nullptr : payload_.data(),
                          payload_.size());
    write_u64(header.data() + 40, csum);

    Sha256 sha;
    sha.update(header.data(), header.size());
    if (!payload_.empty()) sha.update(payload_.data(), payload_.size());
    uint8_t digest[32];
    sha.final(digest);

    wire.clear();
    wire.reserve(static_cast<size_t>(wire_bytes));
    wire.insert(wire.end(), header.begin(), header.end());
    wire.insert(wire.end(), payload_.begin(), payload_.end());
    wire.insert(wire.end(), digest, digest + 32);

    if (stats != nullptr) {
        fill_stats(*stats, wire_bytes);
    }
    finished_ = true;
    return KvEntropyStatus::Ok;
}

// -----------------------------------------------------------------------------
// One-shot wrappers and int4 packing helpers
// -----------------------------------------------------------------------------

KvEntropyStatus kv_entropy_encode_residual32(const int32_t * data, size_t n,
                                             const KvEntropyConfig & cfg,
                                             std::vector<uint8_t> & wire,
                                             KvEntropyStats * stats) {
    if (stats != nullptr) *stats = KvEntropyStats{};
    if (n == 0) {
        wire.clear();
        if (stats != nullptr) stats->status = KvEntropyStatus::EmptyInput;
        return KvEntropyStatus::EmptyInput;
    }
    if (data == nullptr) {
        wire.clear();
        if (stats != nullptr) stats->status = KvEntropyStatus::InvalidArgument;
        return KvEntropyStatus::InvalidArgument;
    }
    KvEntropyEncoder enc;
    KvEntropyStatus st = enc.begin(cfg, KvEntropyValueKind::Residual32);
    if (st == KvEntropyStatus::Ok) st = enc.push(data, n);
    if (st == KvEntropyStatus::Ok) return enc.finish(wire, stats);
    wire.clear();
    if (stats != nullptr) stats->status = st;
    return st;
}

KvEntropyStatus kv_entropy_encode_int8(const int8_t * data, size_t n,
                                       const KvEntropyConfig & cfg,
                                       std::vector<uint8_t> & wire,
                                       KvEntropyStats * stats) {
    if (stats != nullptr) *stats = KvEntropyStats{};
    if (n == 0) {
        wire.clear();
        if (stats != nullptr) stats->status = KvEntropyStatus::EmptyInput;
        return KvEntropyStatus::EmptyInput;
    }
    if (data == nullptr) {
        wire.clear();
        if (stats != nullptr) stats->status = KvEntropyStatus::InvalidArgument;
        return KvEntropyStatus::InvalidArgument;
    }
    KvEntropyEncoder enc;
    KvEntropyStatus st = enc.begin(cfg, KvEntropyValueKind::Int8);
    if (st == KvEntropyStatus::Ok) st = enc.push_int8(data, n);
    if (st == KvEntropyStatus::Ok) return enc.finish(wire, stats);
    wire.clear();
    if (stats != nullptr) stats->status = st;
    return st;
}

KvEntropyStatus kv_entropy_encode_int4(const int8_t * data, size_t n,
                                       const KvEntropyConfig & cfg,
                                       std::vector<uint8_t> & wire,
                                       KvEntropyStats * stats) {
    if (stats != nullptr) *stats = KvEntropyStats{};
    if (n == 0) {
        wire.clear();
        if (stats != nullptr) stats->status = KvEntropyStatus::EmptyInput;
        return KvEntropyStatus::EmptyInput;
    }
    if (data == nullptr) {
        wire.clear();
        if (stats != nullptr) stats->status = KvEntropyStatus::InvalidArgument;
        return KvEntropyStatus::InvalidArgument;
    }
    KvEntropyEncoder enc;
    KvEntropyStatus st = enc.begin(cfg, KvEntropyValueKind::Int4);
    if (st == KvEntropyStatus::Ok) st = enc.push_int4(data, n);
    if (st == KvEntropyStatus::Ok) return enc.finish(wire, stats);
    wire.clear();
    if (stats != nullptr) stats->status = st;
    return st;
}

KvEntropyStatus kv_entropy_pack_int4(const int8_t * values, size_t n,
                                     std::vector<uint8_t> & packed) {
    packed.clear();
    if (n == 0) return KvEntropyStatus::EmptyInput;
    if (values == nullptr) return KvEntropyStatus::InvalidArgument;
    packed.assign((n + 1) / 2, 0);
    for (size_t i = 0; i < n; ++i) {
        const int32_t v = static_cast<int32_t>(values[i]);
        if (v < -8 || v > 7) {
            packed.clear();
            return KvEntropyStatus::InvalidValue;
        }
        const uint8_t nibble = static_cast<uint8_t>(v & 0x0F);
        if ((i & 1u) == 0) {
            packed[i / 2] = nibble;
        } else {
            packed[i / 2] = static_cast<uint8_t>(packed[i / 2] | (nibble << 4));
        }
    }
    return KvEntropyStatus::Ok;
}

KvEntropyStatus kv_entropy_unpack_int4(const uint8_t * packed,
                                       size_t packed_bytes, size_t n,
                                       std::vector<int8_t> & out) {
    out.clear();
    if (n == 0) return KvEntropyStatus::EmptyInput;
    if (packed == nullptr) return KvEntropyStatus::InvalidArgument;
    if (packed_bytes != (n + 1) / 2) return KvEntropyStatus::InvalidArgument;
    out.resize(n);
    for (size_t i = 0; i < n; ++i) {
        const uint8_t byte = packed[i / 2];
        const uint8_t nibble = ((i & 1u) == 0)
                                   ? static_cast<uint8_t>(byte & 0x0Fu)
                                   : static_cast<uint8_t>((byte >> 4) & 0x0Fu);
        out[i] = static_cast<int8_t>((nibble >= 8u)
                                         ? static_cast<int>(nibble) - 16
                                         : static_cast<int>(nibble));
    }
    if ((n & 1u) != 0 && (packed[(n - 1) / 2] >> 4) != 0) {
        out.clear();
        return KvEntropyStatus::NonCanonical;
    }
    return KvEntropyStatus::Ok;
}

// -----------------------------------------------------------------------------
// Decode
// -----------------------------------------------------------------------------

KvEntropyStatus kv_entropy_decode(const uint8_t * wire, size_t wire_len,
                                  std::vector<int32_t> & out,
                                  KvEntropyStats * stats,
                                  const KvEntropyLimits & limits) {
    out.clear();
    auto fail = [stats](KvEntropyStatus st) {
        if (stats != nullptr) {
            *stats = KvEntropyStats{};
            stats->status = st;
        }
        return st;
    };
    if (!kv_entropy_limits_valid(limits)) {
        return fail(KvEntropyStatus::InvalidArgument);
    }
    if (wire == nullptr && wire_len != 0) {
        return fail(KvEntropyStatus::InvalidArgument);
    }
    if (wire_len > limits.max_wire_bytes) {
        return fail(KvEntropyStatus::ExpandedBomb);
    }
    if (wire_len < kKvEntropyHeaderBytes) {
        return fail(KvEntropyStatus::TruncatedWire);
    }
    if (std::memcmp(wire, kMagic, 4) != 0) {
        return fail(KvEntropyStatus::BadMagic);
    }
    const uint16_t version = read_u16(wire + 4);
    if (version != kKvEntropyWireVersion) {
        return fail(KvEntropyStatus::UnsupportedVersion);
    }
    if (wire_len < kKvEntropyHeaderBytes + kKvEntropyTrailerBytes) {
        return fail(KvEntropyStatus::TruncatedWire);
    }

    const uint8_t kind_raw = wire[6];
    if (kind_raw > static_cast<uint8_t>(KvEntropyValueKind::Int4)) {
        return fail(KvEntropyStatus::MalformedHeader);
    }
    const KvEntropyValueKind kind = static_cast<KvEntropyValueKind>(kind_raw);
    const uint8_t flags = wire[7];
    if ((flags & static_cast<uint8_t>(~kKnownFlags)) != 0) {
        return fail(KvEntropyStatus::MalformedHeader);
    }
    const uint32_t row_width = read_u32(wire + 8);
    const uint32_t block_size = read_u32(wire + 12);
    const uint64_t value_count = read_u64(wire + 16);
    const uint32_t block_count = read_u32(wire + 24);
    const uint32_t row_count = read_u32(wire + 28);
    const uint64_t payload_bytes = read_u64(wire + 32);
    const uint64_t stored_checksum = read_u64(wire + 40);
    const uint64_t reserved64 = read_u64(wire + 48);
    const uint32_t stored_modes = read_u32(wire + 56);
    const uint16_t header_bytes = read_u16(wire + 60);
    const uint16_t reserved16 = read_u16(wire + 62);

    if (reserved64 != 0 || reserved16 != 0 ||
        header_bytes != static_cast<uint16_t>(kKvEntropyHeaderBytes)) {
        return fail(KvEntropyStatus::MalformedHeader);
    }
    if (block_size == 0 || block_size > kKvEntropyMaxBlockSize) {
        return fail(KvEntropyStatus::MalformedHeader);
    }
    if (block_size > limits.max_block_size) {
        return fail(KvEntropyStatus::ExpandedBomb);
    }
    if (value_count == 0) {
        return fail(KvEntropyStatus::MalformedHeader);
    }
    if (value_count > limits.max_values ||
        value_count > kKvEntropyHardMaxValues) {
        return fail(KvEntropyStatus::ExpandedBomb);
    }
    const uint64_t expected_blocks64 =
        (value_count + static_cast<uint64_t>(block_size) - 1ull) /
        static_cast<uint64_t>(block_size);
    if (expected_blocks64 > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max()) ||
        static_cast<uint64_t>(block_count) != expected_blocks64) {
        return fail(KvEntropyStatus::MalformedHeader);
    }
    if (block_count > limits.max_blocks) {
        return fail(KvEntropyStatus::ExpandedBomb);
    }
    if ((flags & kFlagRowLayout) != 0) {
        if (row_width == 0 || (value_count % row_width) != 0 ||
            (value_count / row_width) != static_cast<uint64_t>(row_count)) {
            return fail(KvEntropyStatus::MalformedHeader);
        }
    } else {
        if (row_width != 0 || row_count != 0) {
            return fail(KvEntropyStatus::MalformedHeader);
        }
    }
    if (stored_modes == 0 || (stored_modes & ~0x0Fu) != 0) {
        return fail(KvEntropyStatus::MalformedHeader);
    }

    const size_t available = wire_len - kKvEntropyHeaderBytes -
                             kKvEntropyTrailerBytes;
    if (payload_bytes > static_cast<uint64_t>(available)) {
        return fail(KvEntropyStatus::TruncatedWire);
    }
    if (payload_bytes < static_cast<uint64_t>(available)) {
        return fail(KvEntropyStatus::TrailingData);
    }
    const size_t payload_len = static_cast<size_t>(payload_bytes);
    if (static_cast<uint64_t>(block_count) >
        static_cast<uint64_t>(payload_len) / kKvEntropyBlockHeaderBytes) {
        return fail(KvEntropyStatus::MalformedHeader);
    }

    const uint8_t * payload = wire + kKvEntropyHeaderBytes;
    uint64_t csum = fnv1a_continue(kFnvOffsetBasis, wire, 40);
    csum = fnv1a_continue(csum, wire + 48, 16);
    csum = fnv1a_continue(csum, payload, payload_len);
    if (csum != stored_checksum) {
        return fail(KvEntropyStatus::ChecksumMismatch);
    }

    Sha256 sha;
    sha.update(wire, kKvEntropyHeaderBytes);
    if (payload_len > 0) sha.update(payload, payload_len);
    uint8_t digest[32];
    sha.final(digest);
    const uint8_t * trailer = wire + kKvEntropyHeaderBytes + payload_len;
    if (std::memcmp(digest, trailer, 32) != 0) {
        return fail(KvEntropyStatus::ShaMismatch);
    }

    std::vector<int32_t> values;
    values.reserve(static_cast<size_t>(value_count));
    size_t poff = 0;
    uint64_t remaining = value_count;
    uint32_t actual_modes = 0;
    uint32_t mode_counts[4] = {0, 0, 0, 0};

    for (uint32_t b = 0; b < block_count; ++b) {
        if (poff + kKvEntropyBlockHeaderBytes > payload_len) {
            return fail(KvEntropyStatus::MalformedPayload);
        }
        const uint8_t * bh = payload + poff;
        const uint8_t mode = bh[0];
        if (mode > 3) return fail(KvEntropyStatus::MalformedPayload);
        if (bh[1] != 0 || bh[2] != 0 || bh[3] != 0) {
            return fail(KvEntropyStatus::NonCanonical);
        }
        const uint32_t enc_len = read_u32(bh + 4);
        poff += kKvEntropyBlockHeaderBytes;
        if (static_cast<uint64_t>(enc_len) >
            static_cast<uint64_t>(payload_len - poff)) {
            return fail(KvEntropyStatus::MalformedPayload);
        }
        const size_t block_n = static_cast<size_t>(
            std::min<uint64_t>(remaining, static_cast<uint64_t>(block_size)));
        if (block_n == 0) return fail(KvEntropyStatus::MalformedHeader);
        if (static_cast<uint64_t>(enc_len) >
            static_cast<uint64_t>(block_n) * 16ull + 1024ull) {
            return fail(KvEntropyStatus::ExpandedBomb);
        }
        const size_t before = values.size();
        const KvEntropyStatus st = decode_block_payload(
            mode, payload + poff, static_cast<size_t>(enc_len), block_n, kind,
            values);
        if (st != KvEntropyStatus::Ok) return fail(st);
        if (values.size() - before != block_n) {
            return fail(KvEntropyStatus::MalformedPayload);
        }
        poff += static_cast<size_t>(enc_len);
        remaining -= static_cast<uint64_t>(block_n);
        actual_modes |= (1u << mode);
        mode_counts[mode]++;
    }
    if (remaining != 0 || poff != payload_len) {
        return fail(KvEntropyStatus::MalformedPayload);
    }
    if (actual_modes != stored_modes) {
        return fail(KvEntropyStatus::NonCanonical);
    }
    out.swap(values);
    if (stats != nullptr) {
        fill_common_stats(*stats, kind, value_count, row_count, row_width,
                          block_count, mode_counts, actual_modes, payload_bytes,
                          static_cast<uint64_t>(wire_len));
    }
    return KvEntropyStatus::Ok;
}

KvEntropyStatus kv_entropy_decode_int8(const uint8_t * wire, size_t wire_len,
                                       std::vector<int8_t> & out,
                                       KvEntropyStats * stats,
                                       const KvEntropyLimits & limits) {
    out.clear();
    std::vector<int32_t> tmp;
    KvEntropyStats st;
    const KvEntropyStatus rc = kv_entropy_decode(wire, wire_len, tmp, &st, limits);
    if (rc != KvEntropyStatus::Ok) {
        if (stats != nullptr) *stats = st;
        return rc;
    }
    if (st.kind != KvEntropyValueKind::Int8) {
        if (stats != nullptr) {
            *stats = KvEntropyStats{};
            stats->status = KvEntropyStatus::MalformedHeader;
        }
        return KvEntropyStatus::MalformedHeader;
    }
    out.resize(tmp.size());
    for (size_t i = 0; i < tmp.size(); ++i) {
        if (tmp[i] < -128 || tmp[i] > 127) {
            out.clear();
            if (stats != nullptr) {
                *stats = KvEntropyStats{};
                stats->status = KvEntropyStatus::DecodeRange;
            }
            return KvEntropyStatus::DecodeRange;
        }
        out[i] = static_cast<int8_t>(tmp[i]);
    }
    if (stats != nullptr) *stats = st;
    return KvEntropyStatus::Ok;
}

KvEntropyStatus kv_entropy_decode_int4(const uint8_t * wire, size_t wire_len,
                                       std::vector<int8_t> & out,
                                       KvEntropyStats * stats,
                                       const KvEntropyLimits & limits) {
    out.clear();
    std::vector<int32_t> tmp;
    KvEntropyStats st;
    const KvEntropyStatus rc = kv_entropy_decode(wire, wire_len, tmp, &st, limits);
    if (rc != KvEntropyStatus::Ok) {
        if (stats != nullptr) *stats = st;
        return rc;
    }
    if (st.kind != KvEntropyValueKind::Int4) {
        if (stats != nullptr) {
            *stats = KvEntropyStats{};
            stats->status = KvEntropyStatus::MalformedHeader;
        }
        return KvEntropyStatus::MalformedHeader;
    }
    out.resize(tmp.size());
    for (size_t i = 0; i < tmp.size(); ++i) {
        if (tmp[i] < -8 || tmp[i] > 7) {
            out.clear();
            if (stats != nullptr) {
                *stats = KvEntropyStats{};
                stats->status = KvEntropyStatus::DecodeRange;
            }
            return KvEntropyStatus::DecodeRange;
        }
        out[i] = static_cast<int8_t>(tmp[i]);
    }
    if (stats != nullptr) *stats = st;
    return KvEntropyStatus::Ok;
}

} // namespace kventropy
} // namespace cyber_llama
