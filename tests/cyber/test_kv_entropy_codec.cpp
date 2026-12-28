// Standalone synthetic C++17 deterministic unit suite for the clean-room
// classical KV entropy/RLE/bit-level residual codec.
//
// Zero external test framework dependencies. All fixtures are synthetic
// (deterministic LCG, Box-Muller-like transforms). The codec is classical CPU
// code only; nothing here claims quantum advantage or model quality.
// Label: SYNTHETIC / CLASSICAL CPU / NO-QUANTUM.

#include "cyber_llama/kv_entropy_codec.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

namespace {

struct TestRunner {
    int passed = 0;
    int failed = 0;

    void check(bool cond, const char * expr, const char * file, int line,
               const std::string & msg = "") {
        if (cond) {
            ++passed;
        } else {
            ++failed;
            std::fprintf(stderr, "  [FAIL] %s:%d: %s%s%s\n", file, line, expr,
                         msg.empty() ? "" : " -- ", msg.c_str());
        }
    }
};

TestRunner g_tr;

#define CHECK(expr) g_tr.check((expr), #expr, __FILE__, __LINE__)
#define CHECK_MSG(expr, msg) g_tr.check((expr), #expr, __FILE__, __LINE__, (msg))

using namespace cyber_llama::kventropy;

uint64_t g_lcg = 0x0DDB1A5E5BAD5EEDULL;

uint32_t next_u32() {
    g_lcg = g_lcg * 6364136223846793005ULL + 1442695040888963407ULL;
    return static_cast<uint32_t>(g_lcg >> 32);
}

double next_unit() {
    g_lcg = g_lcg * 6364136223846793005ULL + 1442695040888963407ULL;
    return static_cast<double>(g_lcg >> 11) * (1.0 / 9007199254740992.0);
}

// -----------------------------------------------------------------------------
// Synthetic datasets (all labeled synthetic)
// -----------------------------------------------------------------------------

std::vector<int32_t> ds_zeros(size_t n) {
    return std::vector<int32_t>(n, 0);
}

std::vector<int32_t> ds_sparse(size_t n) {
    std::vector<int32_t> v(n, 0);
    for (size_t i = 0; i < n; ++i) {
        if ((i % 32) == 7) v[i] = ((i / 32) % 3 == 0) ? 1 : -1;
        if ((i % 97) == 41) v[i] = 3;
    }
    return v;
}

std::vector<int32_t> ds_gaussian(size_t n) {
    std::vector<int32_t> v(n);
    for (size_t i = 0; i < n; ++i) {
        // Sum of 12 uniforms ~ N(0,1); quantize to small signed residuals.
        double s = 0.0;
        for (int k = 0; k < 12; ++k) s += next_unit();
        const double g = (s - 6.0) * 6.0;
        v[i] = static_cast<int32_t>(std::lround(g));
    }
    return v;
}

std::vector<int32_t> ds_outliers(size_t n) {
    std::vector<int32_t> v(n);
    for (size_t i = 0; i < n; ++i) {
        v[i] = static_cast<int32_t>(next_u32() % 9u) - 4;
    }
    if (n > 5) {
        v[n / 5] = std::numeric_limits<int32_t>::min();
        v[n / 3] = std::numeric_limits<int32_t>::max();
        v[n / 2] = 123456789;
        v[(3 * n) / 4] = -987654321;
    }
    return v;
}

std::vector<int32_t> ds_random32(size_t n) {
    std::vector<int32_t> v(n);
    for (size_t i = 0; i < n; ++i) {
        // Full-range bit pattern via memcpy to stay clear of signed overflow.
        const uint32_t bits = next_u32();
        int32_t x = 0;
        std::memcpy(&x, &bits, sizeof(x));
        v[i] = x;
    }
    return v;
}

std::vector<int8_t> to_int8(const std::vector<int32_t> & src) {
    std::vector<int8_t> out(src.size());
    for (size_t i = 0; i < src.size(); ++i) {
        int32_t v = src[i] % 256;
        if (v > 127) v -= 256;
        if (v < -128) v += 256;
        out[i] = static_cast<int8_t>(v);
    }
    return out;
}

std::vector<int8_t> ds_int4_random(size_t n) {
    std::vector<int8_t> out(n);
    for (size_t i = 0; i < n; ++i) {
        out[i] = static_cast<int8_t>(static_cast<int>(next_u32() % 16u) - 8);
    }
    return out;
}

std::vector<int8_t> to_int4(const std::vector<int32_t> & src) {
    std::vector<int8_t> out(src.size());
    for (size_t i = 0; i < src.size(); ++i) {
        int32_t v = src[i] & 15;
        if (v >= 8) v -= 16;
        out[i] = static_cast<int8_t>(v);
    }
    return out;
}

// -----------------------------------------------------------------------------
// Wire crafting helpers for fail-closed / canonical tests
// -----------------------------------------------------------------------------

void wr16(uint8_t * p, uint16_t v) {
    p[0] = static_cast<uint8_t>(v & 0xFFu);
    p[1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
}

void wr32(uint8_t * p, uint32_t v) {
    p[0] = static_cast<uint8_t>(v & 0xFFu);
    p[1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
    p[2] = static_cast<uint8_t>((v >> 16) & 0xFFu);
    p[3] = static_cast<uint8_t>((v >> 24) & 0xFFu);
}

void wr64(uint8_t * p, uint64_t v) {
    for (int i = 0; i < 8; ++i) p[i] = static_cast<uint8_t>((v >> (8 * i)) & 0xFFu);
}

uint8_t hex_nibble(char c) {
    if (c >= '0' && c <= '9') return static_cast<uint8_t>(c - '0');
    if (c >= 'a' && c <= 'f') return static_cast<uint8_t>(c - 'a' + 10);
    return 0;
}

std::vector<uint8_t> hex_to_bytes(const std::string & hex) {
    std::vector<uint8_t> out(hex.size() / 2, 0);
    for (size_t i = 0; i < out.size(); ++i) {
        out[i] = static_cast<uint8_t>((hex_nibble(hex[2 * i]) << 4) |
                                      hex_nibble(hex[2 * i + 1]));
    }
    return out;
}

// Recompute FNV-1a checksum (skipping its own field) and SHA-256 trailer of a
// complete wire container; used only to forge integrity-valid malformed input.
void seal_wire(std::vector<uint8_t> & wire) {
    const size_t payload_len = wire.size() - kKvEntropyHeaderBytes -
                               kKvEntropyTrailerBytes;
    std::vector<uint8_t> md;
    md.reserve(16 + payload_len);
    md.insert(md.end(), wire.begin(), wire.begin() + 40);
    md.insert(md.end(), wire.begin() + 48, wire.begin() + 64);
    md.insert(md.end(), wire.begin() + 64, wire.begin() + 64 + payload_len);
    const uint64_t csum = kv_entropy_fnv1a64(md.data(), md.size());
    wr64(&wire[40], csum);
    std::vector<uint8_t> full;
    full.reserve(64 + payload_len);
    full.insert(full.end(), wire.begin(), wire.begin() + 64 + payload_len);
    const std::string sha = kv_entropy_sha256_hex(full.data(), full.size());
    const std::vector<uint8_t> digest = hex_to_bytes(sha);
    std::copy(digest.begin(), digest.end(),
              wire.begin() + 64 + static_cast<long>(payload_len));
}

struct BlockRec {
    uint8_t mode = 0;
    std::vector<uint8_t> body;
};

std::vector<uint8_t> make_wire(uint8_t kind, uint32_t block_size,
                               uint64_t value_count, uint32_t block_count,
                               uint32_t row_width, const std::vector<BlockRec> & blocks,
                               uint32_t modes_used) {
    std::vector<uint8_t> payload;
    for (const auto & b : blocks) {
        payload.push_back(b.mode);
        payload.push_back(0);
        payload.push_back(0);
        payload.push_back(0);
        std::vector<uint8_t> len(4, 0);
        wr32(len.data(), static_cast<uint32_t>(b.body.size()));
        payload.insert(payload.end(), len.begin(), len.end());
        payload.insert(payload.end(), b.body.begin(), b.body.end());
    }
    std::vector<uint8_t> wire(kKvEntropyHeaderBytes + payload.size() +
                                  kKvEntropyTrailerBytes,
                              0);
    wire[0] = 'K'; wire[1] = 'V'; wire[2] = 'E'; wire[3] = 'N';
    wr16(&wire[4], kKvEntropyWireVersion);
    wire[6] = kind;
    wire[7] = row_width > 0 ? 1u : 0u;
    wr32(&wire[8], row_width);
    wr32(&wire[12], block_size);
    wr64(&wire[16], value_count);
    wr32(&wire[24], block_count);
    wr32(&wire[28], row_width > 0
                        ? static_cast<uint32_t>(value_count / row_width)
                        : 0u);
    wr64(&wire[32], static_cast<uint64_t>(payload.size()));
    wr32(&wire[56], modes_used);
    wr16(&wire[60], static_cast<uint16_t>(kKvEntropyHeaderBytes));
    std::copy(payload.begin(), payload.end(), wire.begin() + 64);
    seal_wire(wire);
    return wire;
}

// -----------------------------------------------------------------------------
// Round-trip helpers
// -----------------------------------------------------------------------------

KvEntropyStatus roundtrip_r32(const std::vector<int32_t> & data,
                              const KvEntropyConfig & cfg,
                              std::vector<uint8_t> * wire_out = nullptr,
                              KvEntropyStats * stats_out = nullptr) {
    std::vector<uint8_t> wire;
    KvEntropyStats st;
    const KvEntropyStatus es = kv_entropy_encode_residual32(
        data.data(), data.size(), cfg, wire, &st);
    if (es != KvEntropyStatus::Ok) return es;
    CHECK(st.status == KvEntropyStatus::Ok);
    CHECK(st.values == data.size());
    CHECK(st.wire_bytes == wire.size());
    CHECK(wire.size() >= kKvEntropyHeaderBytes + kKvEntropyTrailerBytes);

    std::vector<int32_t> back;
    KvEntropyStats dst;
    const KvEntropyStatus ds = kv_entropy_decode(wire.data(), wire.size(), back, &dst);
    if (ds != KvEntropyStatus::Ok) return ds;
    CHECK(back.size() == data.size());
    if (back != data) return KvEntropyStatus::DecodeRange; // sentinel: mismatch
    CHECK(dst.values == st.values);
    CHECK(dst.blocks == st.blocks);
    CHECK(dst.modes_used == st.modes_used);
    CHECK(dst.payload_bytes == st.payload_bytes);
    CHECK(dst.wire_bytes == st.wire_bytes);
    for (int i = 0; i < 4; ++i) CHECK(dst.mode_counts[i] == st.mode_counts[i]);
    if (wire_out != nullptr) *wire_out = wire;
    if (stats_out != nullptr) *stats_out = st;
    return KvEntropyStatus::Ok;
}

KvEntropyStatus roundtrip_i8(const std::vector<int8_t> & data,
                             const KvEntropyConfig & cfg,
                             std::vector<uint8_t> * wire_out = nullptr,
                             KvEntropyStats * stats_out = nullptr) {
    std::vector<uint8_t> wire;
    KvEntropyStats st;
    const KvEntropyStatus es = kv_entropy_encode_int8(
        data.data(), data.size(), cfg, wire, &st);
    if (es != KvEntropyStatus::Ok) return es;
    std::vector<int8_t> back;
    KvEntropyStats dst;
    const KvEntropyStatus ds = kv_entropy_decode_int8(wire.data(), wire.size(), back, &dst);
    if (ds != KvEntropyStatus::Ok) return ds;
    if (back != data) return KvEntropyStatus::DecodeRange;
    if (wire_out != nullptr) *wire_out = wire;
    if (stats_out != nullptr) *stats_out = st;
    return KvEntropyStatus::Ok;
}

KvEntropyStatus roundtrip_i4(const std::vector<int8_t> & data,
                             const KvEntropyConfig & cfg,
                             std::vector<uint8_t> * wire_out = nullptr,
                             KvEntropyStats * stats_out = nullptr) {
    std::vector<uint8_t> wire;
    KvEntropyStats st;
    const KvEntropyStatus es = kv_entropy_encode_int4(
        data.data(), data.size(), cfg, wire, &st);
    if (es != KvEntropyStatus::Ok) return es;
    std::vector<int8_t> back;
    KvEntropyStats dst;
    const KvEntropyStatus ds = kv_entropy_decode_int4(wire.data(), wire.size(), back, &dst);
    if (ds != KvEntropyStatus::Ok) return ds;
    if (back != data) return KvEntropyStatus::DecodeRange;
    if (wire_out != nullptr) *wire_out = wire;
    if (stats_out != nullptr) *stats_out = st;
    return KvEntropyStatus::Ok;
}

KvEntropyConfig cfg_mode(KvEntropyMode mode, uint32_t block_size = 64,
                         uint32_t row_width = 0) {
    KvEntropyConfig c;
    c.mode = mode;
    c.block_size = block_size;
    c.row_width = row_width;
    return c;
}

// -----------------------------------------------------------------------------
// Tests
// -----------------------------------------------------------------------------

void test_status_names_and_config() {
    CHECK(std::string(kv_entropy_status_reason(KvEntropyStatus::Ok)) == "OK");
    CHECK(std::string(kv_entropy_status_reason(KvEntropyStatus::EmptyInput)) ==
          "NODATA:empty-input");
    CHECK(std::string(kv_entropy_status_reason(KvEntropyStatus::InvalidConfig)) ==
          "NODATA:invalid-config");
    CHECK(std::string(kv_entropy_status_reason(KvEntropyStatus::TruncatedWire)) ==
          "RED:truncated-wire");
    CHECK(std::string(kv_entropy_status_reason(KvEntropyStatus::ChecksumMismatch)) ==
          "RED:checksum-mismatch");
    CHECK(std::string(kv_entropy_status_reason(KvEntropyStatus::ExpandedBomb)) ==
          "RED:expanded-bomb");
    CHECK(std::string(kv_entropy_execution_class()).find("classical") !=
          std::string::npos);
    CHECK(std::string(kv_entropy_execution_class()).find("quantum") !=
          std::string::npos);
    CHECK(std::string(kv_entropy_mode_name(KvEntropyMode::Huffman)) == "huffman");
    CHECK(std::string(kv_entropy_mode_name(KvEntropyMode::Rle)) == "rle");
    CHECK(std::string(kv_entropy_value_kind_name(KvEntropyValueKind::Int4)) == "int4");
    CHECK(kv_entropy_kind_baseline_bits(KvEntropyValueKind::Residual32) == 32);
    CHECK(kv_entropy_kind_baseline_bits(KvEntropyValueKind::Int8) == 8);
    CHECK(kv_entropy_kind_baseline_bits(KvEntropyValueKind::Int4) == 4);

    KvEntropyConfig c;
    CHECK(kv_entropy_config_valid(c));
    c.block_size = 0;
    CHECK(!kv_entropy_config_valid(c));
    c.block_size = kKvEntropyMaxBlockSize + 1;
    CHECK(!kv_entropy_config_valid(c));
    c = KvEntropyConfig{};
    c.mode = static_cast<KvEntropyMode>(9);
    CHECK(!kv_entropy_config_valid(c));
    c = KvEntropyConfig{};
    c.allow_fixed = c.allow_huffman = c.allow_rice = c.allow_rle = false;
    CHECK(!kv_entropy_config_valid(c));
    c = KvEntropyConfig{};
    c.max_values = 0;
    CHECK(!kv_entropy_config_valid(c));
    c = KvEntropyConfig{};
    c.max_values = kKvEntropyHardMaxValues + 1;
    CHECK(!kv_entropy_config_valid(c));
    c = KvEntropyConfig{};
    c.max_wire_bytes = 0;
    CHECK(!kv_entropy_config_valid(c));
    c = KvEntropyConfig{};
    c.max_wire_bytes = kKvEntropyHardMaxWireBytes + 1;
    CHECK(!kv_entropy_config_valid(c));

    KvEntropyLimits lim;
    CHECK(kv_entropy_limits_valid(lim));
    lim.max_values = 0;
    CHECK(!kv_entropy_limits_valid(lim));
    lim = KvEntropyLimits{};
    lim.max_block_size = 0;
    CHECK(!kv_entropy_limits_valid(lim));
    lim = KvEntropyLimits{};
    lim.max_blocks = 0;
    CHECK(!kv_entropy_limits_valid(lim));
    lim = KvEntropyLimits{};
    lim.max_wire_bytes = kKvEntropyHardMaxWireBytes + 1;
    CHECK(!kv_entropy_limits_valid(lim));
}

void test_hash_primitives() {
    CHECK(kv_entropy_sha256_hex("", 0) ==
          "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
    CHECK(kv_entropy_sha256_hex("abc", 3) ==
          "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
    const std::string msg =
        "abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq";
    CHECK(kv_entropy_sha256_hex(msg.data(), msg.size()) ==
          "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1");
    const char hello[] = "hello";
    CHECK(kv_entropy_fnv1a64(reinterpret_cast<const uint8_t *>(hello), 5) ==
          0xa430d84680aabd0bULL);
}

void test_all_modes_exact_roundtrip() {
    const size_t n = 257; // deliberately not a multiple of common block sizes
    const std::vector<int32_t> datasets[] = {
        ds_zeros(n), ds_sparse(n), ds_gaussian(n), ds_outliers(n), ds_random32(n),
    };
    const KvEntropyMode modes[] = {
        KvEntropyMode::Fixed, KvEntropyMode::Huffman,
        KvEntropyMode::Rice, KvEntropyMode::Rle, KvEntropyMode::Auto,
    };
    for (size_t d = 0; d < 5; ++d) {
        for (KvEntropyMode m : modes) {
            KvEntropyConfig c = cfg_mode(m, 64, 0);
            std::vector<uint8_t> w1, w2;
            KvEntropyStats st;
            const KvEntropyStatus rc =
                roundtrip_r32(datasets[d], c, &w1, &st);
            if (rc == KvEntropyStatus::DecodeRange) {
                // Helper sentinel for value mismatch; turn into explicit fail.
                CHECK_MSG(false, "residual32 value mismatch");
            } else {
                CHECK(rc == KvEntropyStatus::Ok);
            }
            // Deterministic wire: same input/config gives bit-identical bytes.
            const KvEntropyStatus rc2 = roundtrip_r32(datasets[d], c, &w2);
            CHECK(rc2 == KvEntropyStatus::Ok);
            CHECK(w1 == w2);
            // Single-block mode mask must match forced mode; auto must be subset.
            if (m != KvEntropyMode::Auto) {
                CHECK((st.modes_used & (1u << static_cast<unsigned>(m))) != 0);
            } else {
                CHECK(st.modes_used != 0);
            }
        }

        // int8 datasets derived from the same synthetic families.
        const std::vector<int8_t> i8 = to_int8(datasets[d]);
        for (KvEntropyMode m : modes) {
            KvEntropyConfig c = cfg_mode(m, 48, 0);
            std::vector<uint8_t> w;
            KvEntropyStats st;
            const KvEntropyStatus rc = roundtrip_i8(i8, c, &w, &st);
            if (rc == KvEntropyStatus::DecodeRange) {
                CHECK_MSG(false, "int8 value mismatch");
            } else {
                CHECK(rc == KvEntropyStatus::Ok);
            }
        }

        // int4 datasets derived from the same synthetic families.
        const std::vector<int8_t> i4 = to_int4(datasets[d]);
        for (KvEntropyMode m : modes) {
            KvEntropyConfig c = cfg_mode(m, 32, 0);
            std::vector<uint8_t> w;
            KvEntropyStats st;
            const KvEntropyStatus rc = roundtrip_i4(i4, c, &w, &st);
            if (rc == KvEntropyStatus::DecodeRange) {
                CHECK_MSG(false, "int4 value mismatch");
            } else {
                CHECK(rc == KvEntropyStatus::Ok);
            }
        }
    }

    // Edge lengths and extremes.
    const int32_t single[1] = {std::numeric_limits<int32_t>::min()};
    const int32_t two[2] = {std::numeric_limits<int32_t>::min(),
                            std::numeric_limits<int32_t>::max()};
    const int8_t i4minmax[2] = {-8, 7};
    for (KvEntropyMode m : modes) {
        KvEntropyConfig c = cfg_mode(m, 1, 0);
        CHECK(roundtrip_r32(std::vector<int32_t>(single, single + 1), c) ==
              KvEntropyStatus::Ok);
        c.block_size = 2;
        CHECK(roundtrip_r32(std::vector<int32_t>(two, two + 2), c) ==
              KvEntropyStatus::Ok);
        CHECK(roundtrip_i4(std::vector<int8_t>(i4minmax, i4minmax + 2), c) ==
              KvEntropyStatus::Ok);
    }
}

void test_rows_and_streaming() {
    const size_t rows = 5;
    const size_t row_width = 37;
    const size_t n = rows * row_width;
    std::vector<int32_t> data = ds_gaussian(n);
    KvEntropyConfig c = cfg_mode(KvEntropyMode::Auto, 32, static_cast<uint32_t>(row_width));
    std::vector<uint8_t> one_shot;
    KvEntropyStats st;
    CHECK(kv_entropy_encode_residual32(data.data(), data.size(), c, one_shot, &st) ==
          KvEntropyStatus::Ok);
    CHECK(st.rows == rows);
    CHECK(st.row_width == row_width);
    CHECK(st.values == n);
    std::vector<int32_t> decoded;
    KvEntropyStats dst;
    CHECK(kv_entropy_decode(one_shot.data(), one_shot.size(), decoded, &dst) ==
          KvEntropyStatus::Ok);
    CHECK(decoded == data);
    CHECK(dst.rows == rows);
    CHECK(dst.row_width == row_width);

    // Streaming chunked encode must be bit-identical to one-shot for any chunking.
    const size_t chunks[] = {1, 7, 32, 33, 1000};
    for (size_t chunk : chunks) {
        KvEntropyEncoder enc;
        CHECK(enc.begin(c, KvEntropyValueKind::Residual32) == KvEntropyStatus::Ok);
        size_t off = 0;
        while (off < data.size()) {
            const size_t take = std::min(chunk, data.size() - off);
            CHECK(enc.push(data.data() + off, take) == KvEntropyStatus::Ok);
            off += take;
        }
        std::vector<uint8_t> streamed;
        KvEntropyStats sst;
        CHECK(enc.finish(streamed, &sst) == KvEntropyStatus::Ok);
        CHECK(streamed == one_shot);
        CHECK(sst.values == st.values);
        CHECK(sst.modes_used == st.modes_used);
    }

    // Empty chunks are no-ops; empty stream fails typed NODATA.
    KvEntropyEncoder enc;
    CHECK(enc.begin(c, KvEntropyValueKind::Residual32) == KvEntropyStatus::Ok);
    CHECK(enc.push(nullptr, 0) == KvEntropyStatus::Ok);
    std::vector<uint8_t> empty_wire;
    CHECK(enc.finish(empty_wire) == KvEntropyStatus::EmptyInput);
    CHECK(empty_wire.empty());
    CHECK(kv_entropy_encode_residual32(data.data(), 0, c, empty_wire) ==
          KvEntropyStatus::EmptyInput);
    CHECK(kv_entropy_encode_residual32(nullptr, 4, c, empty_wire) ==
          KvEntropyStatus::InvalidArgument);

    // Row layout mismatch rejected fail-closed.
    KvEntropyConfig bad = c;
    bad.row_width = 10;
    CHECK(kv_entropy_encode_residual32(data.data(), data.size(), bad, empty_wire) ==
          KvEntropyStatus::ShapeMismatch);

    // Streaming int8 / int4 chunked equality.
    const std::vector<int8_t> i8 = to_int8(data);
    std::vector<uint8_t> wire8;
    CHECK(kv_entropy_encode_int8(i8.data(), i8.size(), c, wire8) ==
          KvEntropyStatus::Ok);
    KvEntropyEncoder e8;
    CHECK(e8.begin(c, KvEntropyValueKind::Int8) == KvEntropyStatus::Ok);
    CHECK(e8.push_int8(i8.data(), 11) == KvEntropyStatus::Ok);
    CHECK(e8.push_int8(i8.data() + 11, i8.size() - 11) == KvEntropyStatus::Ok);
    std::vector<uint8_t> s8;
    CHECK(e8.finish(s8) == KvEntropyStatus::Ok);
    CHECK(s8 == wire8);

    const std::vector<int8_t> i4 = to_int4(data);
    std::vector<uint8_t> wire4;
    CHECK(kv_entropy_encode_int4(i4.data(), i4.size(), c, wire4) ==
          KvEntropyStatus::Ok);
    KvEntropyEncoder e4;
    CHECK(e4.begin(c, KvEntropyValueKind::Int4) == KvEntropyStatus::Ok);
    for (size_t i = 0; i < i4.size(); ++i) {
        CHECK(e4.push_int4(&i4[i], 1) == KvEntropyStatus::Ok);
    }
    std::vector<uint8_t> s4;
    CHECK(e4.finish(s4) == KvEntropyStatus::Ok);
    CHECK(s4 == wire4);

    // Invalid input values / wrong push kind / double finish.
    const int8_t bad_i4[1] = {8};
    CHECK(kv_entropy_encode_int4(bad_i4, 1, c, empty_wire) ==
          KvEntropyStatus::InvalidValue);
    CHECK(kv_entropy_pack_int4(bad_i4, 1, empty_wire) ==
          KvEntropyStatus::InvalidValue);
    KvEntropyEncoder wrong;
    CHECK(wrong.begin(c, KvEntropyValueKind::Int8) == KvEntropyStatus::Ok);
    CHECK(wrong.push_int4(i4.data(), 1) == KvEntropyStatus::InvalidArgument);
    KvEntropyConfig flat = cfg_mode(KvEntropyMode::Auto, 32, 0);
    KvEntropyEncoder dbl;
    CHECK(dbl.begin(flat, KvEntropyValueKind::Residual32) == KvEntropyStatus::Ok);
    CHECK(dbl.push(data.data(), 4) == KvEntropyStatus::Ok);
    CHECK(dbl.finish(empty_wire) == KvEntropyStatus::Ok);
    CHECK(dbl.finish(empty_wire) == KvEntropyStatus::InvalidArgument);
}

void test_int4_packing() {
    std::vector<int8_t> vals = {-8, -7, -1, 0, 1, 7, 3};
    std::vector<uint8_t> nib;
    CHECK(kv_entropy_pack_int4(vals.data(), vals.size(), nib) == KvEntropyStatus::Ok);
    CHECK(nib.size() == 4);
    CHECK(nib[0] == 0x98); // -8 low, -7 high -> 0x8 | 0x90
    CHECK(nib[1] == 0x0F); // -1 low 0xF, 0 high -> 0x0F
    CHECK(nib[2] == 0x71); // 1 low, 7 high
    CHECK(nib[3] == 0x03); // 3 low, odd high nibble zero
    std::vector<int8_t> back;
    CHECK(kv_entropy_unpack_int4(nib.data(), nib.size(), vals.size(), back) ==
          KvEntropyStatus::Ok);
    CHECK(back == vals);
    CHECK(kv_entropy_unpack_int4(nib.data(), nib.size() - 1, vals.size(), back) ==
          KvEntropyStatus::InvalidArgument);
    nib[3] = 0x13; // odd high nibble non-zero -> non-canonical
    CHECK(kv_entropy_unpack_int4(nib.data(), nib.size(), vals.size(), back) ==
          KvEntropyStatus::NonCanonical);
}

void test_auto_block_payload_minimal() {
    std::vector<int32_t> data(64, 0);
    for (size_t i = 0; i < data.size(); ++i) {
        if ((i % 16) == 3) data[i] = 1;
        if ((i % 16) == 7) data[i] = -1;
    }
    const KvEntropyConfig c = cfg_mode(KvEntropyMode::Auto, 64, 0);
    std::vector<uint8_t> auto_wire;
    CHECK(kv_entropy_encode_residual32(data.data(), data.size(), c, auto_wire) ==
          KvEntropyStatus::Ok);
    auto rd32_local = [](const uint8_t * p) {
        return static_cast<uint32_t>(p[0]) |
               (static_cast<uint32_t>(p[1]) << 8) |
               (static_cast<uint32_t>(p[2]) << 16) |
               (static_cast<uint32_t>(p[3]) << 24);
    };
    const uint32_t auto_len = rd32_local(&auto_wire[68]);
    const uint8_t auto_mode = auto_wire[64];

    uint32_t best_len = 0xFFFFFFFFu;
    uint8_t best_mode = 0;
    const KvEntropyMode modes[] = {
        KvEntropyMode::Fixed, KvEntropyMode::Huffman,
        KvEntropyMode::Rice, KvEntropyMode::Rle,
    };
    for (KvEntropyMode m : modes) {
        std::vector<uint8_t> w;
        CHECK(kv_entropy_encode_residual32(data.data(), data.size(),
                                           cfg_mode(m, 64, 0), w) ==
              KvEntropyStatus::Ok);
        const uint32_t len = rd32_local(&w[68]);
        const uint8_t mb = static_cast<uint8_t>(m);
        if (len < best_len || (len == best_len && mb < best_mode)) {
            best_len = len;
            best_mode = mb;
        }
    }
    CHECK_MSG(auto_len == best_len,
              "Auto must minimize actual per-block payload bytes");
    CHECK_MSG(auto_mode == best_mode,
              "Auto tie-break must deterministically pick the lower mode");
}

void test_compression_and_fallback() {
    // Sparse int4: RLE/Huffman/Rice must beat the 4-bit fixed baseline.
    const size_t n = 8192;
    KvEntropyConfig c = cfg_mode(KvEntropyMode::Auto, 256, 0);
    std::vector<int8_t> sparse_i4(n, 0);
    for (size_t i = 0; i < n; ++i) {
        if ((i % 64) == 5) sparse_i4[i] = ((i / 64) % 2 == 0) ? 1 : -1;
    }
    std::vector<uint8_t> wire;
    KvEntropyStats st;
    CHECK(kv_entropy_encode_int4(sparse_i4.data(), sparse_i4.size(), c, wire, &st) ==
          KvEntropyStatus::Ok);
    CHECK(st.baseline_bytes == (n * 4 + 7) / 8);
    CHECK_MSG(wire.size() * 2 < st.baseline_bytes,
              "sparse int4 should compress well below fixed-bit baseline");
    CHECK(st.compression_ratio > 2.0);
    CHECK(st.modes_used != 0);
    std::vector<int8_t> back;
    CHECK(kv_entropy_decode_int4(wire.data(), wire.size(), back) ==
          KvEntropyStatus::Ok);
    CHECK(back == sparse_i4);

    // Structured int8 runs (piecewise constant) must beat 8-bit baseline.
    std::vector<int8_t> runs(n);
    for (size_t i = 0; i < n; ++i) {
        runs[i] = static_cast<int8_t>((static_cast<int>((i / 128) % 5) - 2));
    }
    std::vector<uint8_t> wire8;
    KvEntropyStats st8;
    CHECK(kv_entropy_encode_int8(runs.data(), runs.size(), c, wire8, &st8) ==
          KvEntropyStatus::Ok);
    CHECK_MSG(wire8.size() * 3 < st8.baseline_bytes,
              "structured int8 runs should beat fixed-bit baseline");
    CHECK(st8.compression_ratio > 3.0);

    // Gaussian residuals: sparse-ish small magnitudes should beat 32-bit baseline.
    const std::vector<int32_t> g = ds_gaussian(4096);
    std::vector<uint8_t> wg;
    KvEntropyStats stg;
    CHECK(kv_entropy_encode_residual32(g.data(), g.size(), c, wg, &stg) ==
          KvEntropyStatus::Ok);
    CHECK_MSG(wg.size() * 2 < stg.baseline_bytes,
              "small Gaussian residuals should compress below 32-bit baseline");
    CHECK(stg.compression_ratio > 2.0);

    // Gaussian int8 quantization should also beat 8-bit baseline modestly.
    const std::vector<int8_t> g8 = to_int8(g);
    std::vector<uint8_t> wg8;
    KvEntropyStats stg8;
    CHECK(kv_entropy_encode_int8(g8.data(), g8.size(), c, wg8, &stg8) ==
          KvEntropyStatus::Ok);
    CHECK_MSG(wg8.size() < stg8.baseline_bytes,
              "Gaussian-derived int8 should beat raw 8-bit baseline");

    // Full-range random int4: Auto must not expand hugely vs 4-bit baseline.
    const size_t nr = 4096;
    const std::vector<int8_t> rand4 = ds_int4_random(nr);
    std::vector<uint8_t> wr;
    KvEntropyStats str;
    CHECK(kv_entropy_encode_int4(rand4.data(), rand4.size(), c, wr, &str) ==
          KvEntropyStatus::Ok);
    const uint64_t overhead_limit = 96 + static_cast<uint64_t>(str.blocks) * 16;
    CHECK_MSG(wr.size() <= str.baseline_bytes + overhead_limit,
              "random int4 must fall back close to fixed baseline");
    CHECK(str.mode_counts[static_cast<size_t>(KvEntropyMode::Fixed)] > 0);
    CHECK(str.compression_ratio < 1.05);
    std::vector<int8_t> rb;
    CHECK(kv_entropy_decode_int4(wr.data(), wr.size(), rb) == KvEntropyStatus::Ok);
    CHECK(rb == rand4);

    // Full-range random int32: Auto must fall back close to 32-bit baseline.
    const std::vector<int32_t> rand32 = ds_random32(2048);
    std::vector<uint8_t> w32;
    KvEntropyStats st32;
    CHECK(kv_entropy_encode_residual32(rand32.data(), rand32.size(), c, w32, &st32) ==
          KvEntropyStatus::Ok);
    const uint64_t oh32 = 96 + static_cast<uint64_t>(st32.blocks) * 16;
    CHECK_MSG(w32.size() <= st32.baseline_bytes + oh32,
              "random int32 must fall back close to fixed baseline");
    CHECK(st32.mode_counts[static_cast<size_t>(KvEntropyMode::Fixed)] > 0);
    CHECK(st32.compression_ratio < 1.05);

    // All-zero large block compresses strongly.
    std::vector<uint8_t> wz;
    KvEntropyStats stz;
    const std::vector<int32_t> zeros = ds_zeros(8192);
    CHECK(kv_entropy_encode_residual32(zeros.data(), zeros.size(), c, wz, &stz) ==
          KvEntropyStatus::Ok);
    CHECK(stz.compression_ratio > 10.0);
}

void test_header_determinism_and_receipt() {
    const std::vector<int32_t> data = ds_gaussian(700);
    KvEntropyConfig c = cfg_mode(KvEntropyMode::Auto, 64, 0);
    std::vector<uint8_t> w1, w2;
    KvEntropyStats st1, st2;
    CHECK(kv_entropy_encode_residual32(data.data(), data.size(), c, w1, &st1) ==
          KvEntropyStatus::Ok);
    CHECK(kv_entropy_encode_residual32(data.data(), data.size(), c, w2, &st2) ==
          KvEntropyStatus::Ok);
    CHECK(w1 == w2);

    // Header fields self-describe the payload deterministically.
    CHECK(std::memcmp(w1.data(), "KVEN", 4) == 0);
    CHECK(w1[4] == 1 && w1[5] == 0); // version 1
    CHECK(w1[6] == 0);               // residual32
    CHECK(w1[7] == 0);               // flat
    auto rd32 = [](const uint8_t * p) {
        return static_cast<uint32_t>(p[0]) |
               (static_cast<uint32_t>(p[1]) << 8) |
               (static_cast<uint32_t>(p[2]) << 16) |
               (static_cast<uint32_t>(p[3]) << 24);
    };
    auto rd64 = [](const uint8_t * p) {
        uint64_t v = 0;
        for (int i = 0; i < 8; ++i) v |= static_cast<uint64_t>(p[i]) << (8 * i);
        return v;
    };
    CHECK(rd32(&w1[12]) == 64);
    CHECK(rd64(&w1[16]) == data.size());
    CHECK(rd32(&w1[24]) == (data.size() + 63) / 64);
    CHECK(rd64(&w1[32]) == w1.size() - kKvEntropyHeaderBytes - kKvEntropyTrailerBytes);
    CHECK(rd32(&w1[56]) == st1.modes_used);
    CHECK(w1[60] == 64 && w1[61] == 0);

    // Walk block headers: mode mask/counts must match stats exactly.
    uint32_t mask = 0;
    uint32_t counts[4] = {0, 0, 0, 0};
    size_t off = 64;
    const size_t payload_end = 64 + static_cast<size_t>(rd64(&w1[32]));
    while (off < payload_end) {
        const uint8_t mode = w1[off];
        CHECK(mode <= 3);
        CHECK(w1[off + 1] == 0 && w1[off + 2] == 0 && w1[off + 3] == 0);
        const uint32_t elen = rd32(&w1[off + 4]);
        mask |= (1u << mode);
        counts[mode]++;
        off += 8 + elen;
    }
    CHECK(off == payload_end);
    CHECK(mask == st1.modes_used);
    for (int i = 0; i < 4; ++i) CHECK(counts[i] == st1.mode_counts[i]);

    // Receipt determinism and binding.
    const KvEntropyReceipt r1 = kv_entropy_receipt(w1, st1);
    const KvEntropyReceipt r2 = kv_entropy_receipt(w2, st2);
    CHECK(r1.canonical == r2.canonical);
    CHECK(r1.sha256 == r2.sha256);
    CHECK(r1.receipt_sha256 == r2.receipt_sha256);
    CHECK(r1.sha256.size() == 64);
    CHECK(r1.sha256.find_first_not_of("0123456789abcdef") == std::string::npos);
    CHECK(r1.sha256 == kv_entropy_sha256_hex(w1.data(), w1.size()));
    CHECK(r1.receipt_sha256 == kv_entropy_sha256_hex(r1.canonical.data(),
                                                    r1.canonical.size()));
    CHECK(r1.canonical.find("kv-entropy-receipt/v1") == 0);
    CHECK(r1.canonical.find(r1.sha256) != std::string::npos);
    CHECK(r1.values == data.size());
    CHECK(r1.blocks == st1.blocks);
    CHECK(r1.compression_ratio == st1.compression_ratio);

    // Different payload changes the wire digest / receipt.
    std::vector<int32_t> other = data;
    other[0] += 1;
    std::vector<uint8_t> w3;
    KvEntropyStats st3;
    CHECK(kv_entropy_encode_residual32(other.data(), other.size(), c, w3, &st3) ==
          KvEntropyStatus::Ok);
    const KvEntropyReceipt r3 = kv_entropy_receipt(w3, st3);
    CHECK(r3.sha256 != r1.sha256);
    CHECK(r3.canonical != r1.canonical);
    CHECK(w3 != w1);
}

void test_truncation_tamper_and_limits() {
    const std::vector<int32_t> data = ds_gaussian(513);
    KvEntropyConfig c = cfg_mode(KvEntropyMode::Auto, 64, 0);
    std::vector<uint8_t> wire;
    KvEntropyStats st;
    CHECK(kv_entropy_encode_residual32(data.data(), data.size(), c, wire, &st) ==
          KvEntropyStatus::Ok);
    std::vector<int32_t> out;
    KvEntropyStats dst;

    // Truncation at every structural boundary.
    const size_t trunc_lens[] = {0, 1, 63, 64, 95, wire.size() / 2, wire.size() - 1};
    for (size_t tl : trunc_lens) {
        const KvEntropyStatus rc =
            kv_entropy_decode(wire.data(), tl, out, &dst);
        CHECK(rc == KvEntropyStatus::TruncatedWire);
    }
    // Null pointer rejected.
    CHECK(kv_entropy_decode(nullptr, 10, out, &dst) ==
          KvEntropyStatus::InvalidArgument);

    // Trailing byte rejected.
    {
        std::vector<uint8_t> ext = wire;
        ext.push_back(0);
        CHECK(kv_entropy_decode(ext.data(), ext.size(), out, &dst) ==
              KvEntropyStatus::TrailingData);
    }
    // Bad magic / version / checksum / SHA / reserved header fields.
    {
        std::vector<uint8_t> t = wire;
        t[0] ^= 0xFF;
        CHECK(kv_entropy_decode(t.data(), t.size(), out, &dst) ==
              KvEntropyStatus::BadMagic);
    }
    {
        std::vector<uint8_t> t = wire;
        t[4] = 2;
        CHECK(kv_entropy_decode(t.data(), t.size(), out, &dst) ==
              KvEntropyStatus::UnsupportedVersion);
    }
    {
        std::vector<uint8_t> t = wire;
        t[64 + 2] ^= 0x01; // payload bit flip
        CHECK(kv_entropy_decode(t.data(), t.size(), out, &dst) ==
              KvEntropyStatus::ChecksumMismatch);
    }
    {
        std::vector<uint8_t> t = wire;
        t[40] ^= 0x01; // stored checksum flip
        CHECK(kv_entropy_decode(t.data(), t.size(), out, &dst) ==
              KvEntropyStatus::ChecksumMismatch);
    }
    {
        std::vector<uint8_t> t = wire;
        t[t.size() - 1] ^= 0x01; // SHA trailer only
        CHECK(kv_entropy_decode(t.data(), t.size(), out, &dst) ==
              KvEntropyStatus::ShaMismatch);
    }
    {
        std::vector<uint8_t> t = wire;
        t[48] = 1; // reserved64
        CHECK(kv_entropy_decode(t.data(), t.size(), out, &dst) ==
              KvEntropyStatus::MalformedHeader);
    }
    {
        std::vector<uint8_t> t = wire;
        t[60] = 65; // header_bytes
        CHECK(kv_entropy_decode(t.data(), t.size(), out, &dst) ==
              KvEntropyStatus::MalformedHeader);
    }
    {
        std::vector<uint8_t> t = wire;
        t[6] = 9; // invalid kind
        CHECK(kv_entropy_decode(t.data(), t.size(), out, &dst) ==
              KvEntropyStatus::MalformedHeader);
    }
    {
        std::vector<uint8_t> t = wire;
        wr32(&t[56], 0); // modes_used must be nonzero
        seal_wire(t);
        CHECK(kv_entropy_decode(t.data(), t.size(), out, &dst) ==
              KvEntropyStatus::MalformedHeader);
    }
    {
        std::vector<uint8_t> t = wire;
        const uint32_t orig = static_cast<uint32_t>(t[56]) |
                              (static_cast<uint32_t>(t[57]) << 8) |
                              (static_cast<uint32_t>(t[58]) << 16) |
                              (static_cast<uint32_t>(t[59]) << 24);
        const uint32_t fake = (orig == 1u) ? 2u : 1u;
        wr32(&t[56], fake);
        seal_wire(t);
        CHECK(kv_entropy_decode(t.data(), t.size(), out, &dst) ==
              KvEntropyStatus::NonCanonical);
    }

    // Decode limits (typed expansion-bomb guards on a legitimate wire).
    {
        KvEntropyLimits lim;
        lim.max_values = data.size() - 1;
        CHECK(kv_entropy_decode(wire.data(), wire.size(), out, &dst, lim) ==
              KvEntropyStatus::ExpandedBomb);
        lim = KvEntropyLimits{};
        lim.max_wire_bytes = wire.size() - 1;
        CHECK(kv_entropy_decode(wire.data(), wire.size(), out, &dst, lim) ==
              KvEntropyStatus::ExpandedBomb);
        lim = KvEntropyLimits{};
        lim.max_block_size = 32;
        CHECK(kv_entropy_decode(wire.data(), wire.size(), out, &dst, lim) ==
              KvEntropyStatus::ExpandedBomb);
        lim = KvEntropyLimits{};
        lim.max_blocks = 2;
        CHECK(kv_entropy_decode(wire.data(), wire.size(), out, &dst, lim) ==
              KvEntropyStatus::ExpandedBomb);
        lim = KvEntropyLimits{};
        lim.max_values = 0;
        CHECK(kv_entropy_decode(wire.data(), wire.size(), out, &dst, lim) ==
              KvEntropyStatus::InvalidArgument);
    }
    // Encode limits.
    {
        KvEntropyConfig small = c;
        small.max_values = 100;
        std::vector<uint8_t> w;
        CHECK(kv_entropy_encode_residual32(data.data(), data.size(), small, w) ==
              KvEntropyStatus::EncodeLimit);
        small = c;
        small.max_wire_bytes = 128;
        CHECK(kv_entropy_encode_residual32(data.data(), data.size(), small, w) ==
              KvEntropyStatus::EncodeLimit);
    }
}

void test_crafted_malformed_and_bombs() {
    std::vector<int32_t> out;
    KvEntropyStats dst;

    // Header claims absurd value_count -> expansion bomb before allocation.
    {
        std::vector<BlockRec> blks(1);
        blks[0].mode = 0;
        blks[0].body = {0};
        std::vector<uint8_t> w = make_wire(0, 1, 1, 1, 0, blks, 1);
        wr64(&w[16], 1ull << 40);
        seal_wire(w);
        CHECK(kv_entropy_decode(w.data(), w.size(), out, &dst) ==
              KvEntropyStatus::ExpandedBomb);
    }
    // Header value_count zero.
    {
        std::vector<BlockRec> blks(1);
        blks[0].mode = 0;
        blks[0].body = {0};
        std::vector<uint8_t> w = make_wire(0, 1, 0, 1, 0, blks, 1);
        CHECK(kv_entropy_decode(w.data(), w.size(), out, &dst) ==
              KvEntropyStatus::MalformedHeader);
    }
    // Header block_count mismatch.
    {
        std::vector<BlockRec> blks(1);
        blks[0].mode = 0;
        blks[0].body = {0};
        std::vector<uint8_t> w = make_wire(0, 1, 1, 2, 0, blks, 1);
        CHECK(kv_entropy_decode(w.data(), w.size(), out, &dst) ==
              KvEntropyStatus::MalformedHeader);
    }
    // Row layout flag mismatch.
    {
        std::vector<BlockRec> blks(1);
        blks[0].mode = 0;
        blks[0].body = {0};
        std::vector<uint8_t> w = make_wire(0, 1, 1, 1, 0, blks, 1);
        w[7] = 1; // claims row layout but row_width/row_count are zero
        seal_wire(w);
        CHECK(kv_entropy_decode(w.data(), w.size(), out, &dst) ==
              KvEntropyStatus::MalformedHeader);
    }
    // Invalid block mode.
    {
        std::vector<BlockRec> blks(1);
        blks[0].mode = 7;
        std::vector<uint8_t> w = make_wire(0, 1, 1, 1, 0, blks, 1);
        CHECK(kv_entropy_decode(w.data(), w.size(), out, &dst) ==
              KvEntropyStatus::MalformedPayload);
    }
    // Block header reserved byte non-zero.
    {
        std::vector<BlockRec> blks(1);
        blks[0].mode = 0;
        blks[0].body = {0};
        std::vector<uint8_t> w = make_wire(0, 1, 1, 1, 0, blks, 1);
        w[64 + 1] = 1;
        seal_wire(w);
        CHECK(kv_entropy_decode(w.data(), w.size(), out, &dst) ==
              KvEntropyStatus::NonCanonical);
    }
    // Fixed non-canonical width: bits=4 but all decoded values are zero.
    {
        std::vector<BlockRec> blks(1);
        blks[0].mode = 0;
        blks[0].body = {4, 0, 0, 0, 0};
        std::vector<uint8_t> w = make_wire(0, 8, 8, 1, 0, blks, 1);
        CHECK(kv_entropy_decode(w.data(), w.size(), out, &dst) ==
              KvEntropyStatus::NonCanonical);
    }
    // Fixed block payload length mismatches bit count.
    {
        std::vector<BlockRec> blks(1);
        blks[0].mode = 0;
        blks[0].body = {4, 0};
        std::vector<uint8_t> w = make_wire(0, 8, 8, 1, 0, blks, 1);
        CHECK(kv_entropy_decode(w.data(), w.size(), out, &dst) ==
              KvEntropyStatus::MalformedPayload);
    }
    // Fixed bits wider than the int4 kind.
    {
        std::vector<BlockRec> blks(1);
        blks[0].mode = 0;
        blks[0].body = {5, 0, 0, 0, 0, 0};
        std::vector<uint8_t> w = make_wire(2, 8, 8, 1, 0, blks, 1);
        CHECK(kv_entropy_decode(w.data(), w.size(), out, &dst) ==
              KvEntropyStatus::MalformedPayload);
    }
    // RLE overlong varint is non-canonical.
    {
        std::vector<BlockRec> blks(1);
        blks[0].mode = 3;
        blks[0].body = {0x81, 0x00, 0x00, 0x01};
        std::vector<uint8_t> w = make_wire(0, 1, 1, 1, 0, blks, 1u << 3);
        CHECK(kv_entropy_decode(w.data(), w.size(), out, &dst) ==
              KvEntropyStatus::NonCanonical);
    }
    // RLE run expands beyond declared block count -> bomb.
    {
        std::vector<BlockRec> blks(1);
        blks[0].mode = 3;
        blks[0].body = {0x01, 0x00, 0x02};
        std::vector<uint8_t> w = make_wire(0, 1, 1, 1, 0, blks, 1u << 3);
        CHECK(kv_entropy_decode(w.data(), w.size(), out, &dst) ==
              KvEntropyStatus::ExpandedBomb);
    }
    // RLE zero-length run rejected.
    {
        std::vector<BlockRec> blks(1);
        blks[0].mode = 3;
        blks[0].body = {0x01, 0x00, 0x00};
        std::vector<uint8_t> w = make_wire(0, 1, 1, 1, 0, blks, 1u << 3);
        CHECK(kv_entropy_decode(w.data(), w.size(), out, &dst) ==
              KvEntropyStatus::MalformedPayload);
    }
    // RLE value outside int4 range -> decode range RED.
    {
        std::vector<BlockRec> blks(1);
        blks[0].mode = 3;
        blks[0].body = {0x01, 0x10, 0x01}; // zigzag 16 -> +8
        std::vector<uint8_t> w = make_wire(2, 1, 1, 1, 0, blks, 1u << 3);
        CHECK(kv_entropy_decode(w.data(), w.size(), out, &dst) ==
              KvEntropyStatus::DecodeRange);
    }
    // RLE adjacent equal runs -> non-canonical.
    {
        std::vector<BlockRec> blks(1);
        blks[0].mode = 3;
        blks[0].body = {0x02, 0x00, 0x01, 0x00, 0x01};
        std::vector<uint8_t> w = make_wire(0, 2, 2, 1, 0, blks, 1u << 3);
        CHECK(kv_entropy_decode(w.data(), w.size(), out, &dst) ==
              KvEntropyStatus::NonCanonical);
    }
    // Huffman incomplete Kraft sum -> non-canonical.
    {
        std::vector<BlockRec> blks(1);
        blks[0].mode = 1;
        blks[0].body = {0x02, 0x00, 0x01, 0x02, 0x02}; // alpha 2, lens 1 and 2
        std::vector<uint8_t> w = make_wire(0, 2, 2, 1, 0, blks, 1u << 1);
        CHECK(kv_entropy_decode(w.data(), w.size(), out, &dst) ==
              KvEntropyStatus::NonCanonical);
    }
    // Huffman duplicate/unsorted symbols -> non-canonical.
    {
        std::vector<BlockRec> blks(1);
        blks[0].mode = 1;
        // alpha 2, symbols +2 (zigzag4) then +1 (zigzag2), both len 1.
        blks[0].body = {0x02, 0x04, 0x01, 0x02, 0x01, 0x00};
        std::vector<uint8_t> w = make_wire(0, 2, 2, 1, 0, blks, 1u << 1);
        CHECK(kv_entropy_decode(w.data(), w.size(), out, &dst) ==
              KvEntropyStatus::NonCanonical);
    }
    // Huffman single-symbol trailing garbage rejected.
    {
        std::vector<BlockRec> blks(1);
        blks[0].mode = 1;
        blks[0].body = {0x01, 0x00, 0x00, 0xFF};
        std::vector<uint8_t> w = make_wire(0, 4, 4, 1, 0, blks, 1u << 1);
        CHECK(kv_entropy_decode(w.data(), w.size(), out, &dst) ==
              KvEntropyStatus::MalformedPayload);
    }
    // Rice invalid parameter bit-width and non-zero padding.
    {
        std::vector<BlockRec> blks(1);
        blks[0].mode = 2;
        blks[0].body = {32, 0x00};
        std::vector<uint8_t> w = make_wire(0, 1, 1, 1, 0, blks, 1u << 2);
        CHECK(kv_entropy_decode(w.data(), w.size(), out, &dst) ==
              KvEntropyStatus::MalformedPayload);
    }
    {
        std::vector<BlockRec> blks(1);
        blks[0].mode = 2;
        blks[0].body = {0, 0x80}; // q=0 terminator, high padding bit set
        std::vector<uint8_t> w = make_wire(0, 1, 1, 1, 0, blks, 1u << 2);
        CHECK(kv_entropy_decode(w.data(), w.size(), out, &dst) ==
              KvEntropyStatus::NonCanonical);
    }
    // Rice remainder arithmetic overflow (q=2 with k=31 -> z > UINT32_MAX).
    {
        std::vector<BlockRec> blks(1);
        blks[0].mode = 2;
        blks[0].body = {31, 0x03, 0x00, 0x00, 0x00, 0x00};
        std::vector<uint8_t> w = make_wire(0, 1, 1, 1, 0, blks, 1u << 2);
        CHECK(kv_entropy_decode(w.data(), w.size(), out, &dst) ==
              KvEntropyStatus::DecodeOverflow);
    }
    // Decoded typed wrappers reject wrong header kind.
    {
        std::vector<BlockRec> blks(1);
        blks[0].mode = 0;
        blks[0].body = {0};
        std::vector<uint8_t> w = make_wire(2, 1, 1, 1, 0, blks, 1);
        std::vector<int32_t> i32;
        CHECK(kv_entropy_decode(w.data(), w.size(), i32, &dst) ==
              KvEntropyStatus::Ok);
        std::vector<int8_t> i8;
        CHECK(kv_entropy_decode_int8(w.data(), w.size(), i8, &dst) ==
              KvEntropyStatus::MalformedHeader);
    }
}

void test_large_bounds_and_performance() {
    const size_t n = 131072; // 128 KiB int8 / 64 KiB int4 / 512 KiB int32
    const std::vector<int32_t> base = ds_gaussian(static_cast<size_t>(n / 4));
    std::vector<int8_t> i8(n);
    std::vector<int8_t> i4(n);
    std::vector<int32_t> r32(n);
    for (size_t i = 0; i < n; ++i) {
        const int32_t g = base[i % base.size()];
        int8_t v8 = static_cast<int8_t>(std::max(-128, std::min(127, g)));
        i8[i] = v8;
        int32_t v4 = g & 15;
        if (v4 >= 8) v4 -= 16;
        i4[i] = static_cast<int8_t>(v4);
        r32[i] = g * 37 - (static_cast<int32_t>(i % 11) - 5);
    }
    KvEntropyConfig c = cfg_mode(KvEntropyMode::Auto, 256, 0);
    const auto t0 = std::chrono::steady_clock::now();

    std::vector<uint8_t> w8, w4, w32;
    KvEntropyStats s8, s4, s32;
    CHECK(kv_entropy_encode_int8(i8.data(), i8.size(), c, w8, &s8) ==
          KvEntropyStatus::Ok);
    CHECK(kv_entropy_encode_int4(i4.data(), i4.size(), c, w4, &s4) ==
          KvEntropyStatus::Ok);
    CHECK(kv_entropy_encode_residual32(r32.data(), r32.size(), c, w32, &s32) ==
          KvEntropyStatus::Ok);

    std::vector<int8_t> b8, b4;
    std::vector<int32_t> b32;
    CHECK(kv_entropy_decode_int8(w8.data(), w8.size(), b8) == KvEntropyStatus::Ok);
    CHECK(kv_entropy_decode_int4(w4.data(), w4.size(), b4) == KvEntropyStatus::Ok);
    CHECK(kv_entropy_decode(w32.data(), w32.size(), b32) == KvEntropyStatus::Ok);
    CHECK(b8 == i8);
    CHECK(b4 == i4);
    CHECK(b32 == r32);
    CHECK(w8.size() < s8.baseline_bytes);
    CHECK_MSG(w4.size() <= s4.baseline_bytes + 96 +
                                 static_cast<uint64_t>(s4.blocks) * 16,
              "large near-random int4 must fall back close to 4-bit baseline");
    CHECK(w32.size() * 2 < s32.baseline_bytes);

    const auto t1 = std::chrono::steady_clock::now();
    const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    CHECK_MSG(ms < 15000.0, "large synthetic encode/decode should remain bounded");
    std::printf("  [perf, synthetic classical CPU] n=%zu int8=%zu int4=%zu "
                "int32=%zu wire bytes, %.1f ms\n",
                n, w8.size(), w4.size(), w32.size(), ms);

    // Huge all-zero stream: bounded output and exact decode.
    std::vector<int32_t> zeros(n, 0);
    std::vector<uint8_t> wz;
    KvEntropyStats sz;
    CHECK(kv_entropy_encode_residual32(zeros.data(), zeros.size(), c, wz, &sz) ==
          KvEntropyStatus::Ok);
    CHECK(sz.compression_ratio > 10.0);
    std::vector<int32_t> bz;
    CHECK(kv_entropy_decode(wz.data(), wz.size(), bz) == KvEntropyStatus::Ok);
    CHECK(bz == zeros);
}

} // namespace

int main() {
    std::printf("test_kv_entropy_codec (SYNTHETIC fixtures, classical CPU, "
                "no-quantum)\n");
    test_status_names_and_config();
    test_hash_primitives();
    test_all_modes_exact_roundtrip();
    test_rows_and_streaming();
    test_int4_packing();
    test_auto_block_payload_minimal();
    test_compression_and_fallback();
    test_header_determinism_and_receipt();
    test_truncation_tamper_and_limits();
    test_crafted_malformed_and_bombs();
    test_large_bounds_and_performance();
    std::printf("kv_entropy_codec: %d passed, %d failed\n", g_tr.passed,
                g_tr.failed);
    return g_tr.failed == 0 ? 0 : 1;
}