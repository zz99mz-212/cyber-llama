// Clean-room classical composed KV compression stack (R221).
// C++17 standard library only. No quantum/accelerator claim.
// Deterministic: identical inputs/config produce bit-identical wire bytes.

#include "cyber_llama/kv_compression_stack.hpp"

#include "cyber_llama/kv_entropy_codec.hpp"
#include "cyber_llama/kv_error_compensation.hpp"
#include "cyber_llama/kv_head_sharing.hpp"
#include "cyber_llama/kv_outlier_codec.hpp"
#include "cyber_llama/kv_quant_ladder.hpp"
#include "cyber_llama/spectral_tensor_kv.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <utility>

namespace cyber_llama {
namespace kvstack {

namespace {

constexpr uint64_t kFnvOffsetBasis = 14695981039346656037ULL;
constexpr uint64_t kFnvPrime       = 1099511628211ULL;

// -----------------------------------------------------------------------------
// Little-endian scalar helpers
// -----------------------------------------------------------------------------

void push_u32(std::vector<uint8_t> & b, uint32_t v) {
    b.push_back(static_cast<uint8_t>(v & 0xFFu));
    b.push_back(static_cast<uint8_t>((v >> 8) & 0xFFu));
    b.push_back(static_cast<uint8_t>((v >> 16) & 0xFFu));
    b.push_back(static_cast<uint8_t>((v >> 24) & 0xFFu));
}
void push_f32(std::vector<uint8_t> & b, float f) {
    uint32_t bits = 0;
    static_assert(sizeof(bits) == sizeof(f), "f32 must be 4 bytes");
    std::memcpy(&bits, &f, sizeof(bits));
    push_u32(b, bits);
}

uint16_t load_u16(const uint8_t * p) {
    return static_cast<uint16_t>(static_cast<uint16_t>(p[0]) |
                                 (static_cast<uint16_t>(p[1]) << 8));
}
uint32_t load_u32(const uint8_t * p) {
    return static_cast<uint32_t>(p[0]) |
           (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) |
           (static_cast<uint32_t>(p[3]) << 24);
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
void write_u16_at(uint8_t * p, uint16_t v) {
    p[0] = static_cast<uint8_t>(v & 0xFFu);
    p[1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
}
void write_u32_at(uint8_t * p, uint32_t v) {
    p[0] = static_cast<uint8_t>(v & 0xFFu);
    p[1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
    p[2] = static_cast<uint8_t>((v >> 16) & 0xFFu);
    p[3] = static_cast<uint8_t>((v >> 24) & 0xFFu);
}
void write_u64_at(uint8_t * p, uint64_t v) {
    for (int i = 0; i < 8; ++i) p[i] = static_cast<uint8_t>((v >> (8 * i)) & 0xFFu);
}
void write_f64_at(uint8_t * p, double d) {
    uint64_t bits = 0;
    static_assert(sizeof(bits) == sizeof(d), "f64 must be 8 bytes");
    std::memcpy(&bits, &d, sizeof(bits));
    write_u64_at(p, bits);
}
double load_f64(const uint8_t * p) {
    const uint64_t bits = load_u64(p);
    double d = 0.0;
    std::memcpy(&d, &bits, sizeof(d));
    return d;
}

uint64_t fnv_feed(uint64_t h, const uint8_t * data, size_t len) {
    if (data == nullptr) return h;
    for (size_t i = 0; i < len; ++i) {
        h ^= static_cast<uint64_t>(data[i]);
        h *= kFnvPrime;
    }
    return h;
}

bool all_finite(const std::vector<float> & v) {
    for (float x : v) {
        if (!std::isfinite(x)) return false;
    }
    return true;
}

bool is_power_of_two(uint32_t v) {
    return v != 0 && (v & (v - 1u)) == 0;
}

std::vector<uint32_t> sorted_unique_u32(const std::vector<uint32_t> & in) {
    std::vector<uint32_t> out = in;
    std::sort(out.begin(), out.end());
    out.erase(std::unique(out.begin(), out.end()), out.end());
    return out;
}

std::vector<uint8_t> sorted_unique_u8(const std::vector<uint8_t> & in) {
    std::vector<uint8_t> out = in;
    std::sort(out.begin(), out.end());
    out.erase(std::unique(out.begin(), out.end()), out.end());
    return out;
}

// -----------------------------------------------------------------------------
// Envelope integrity
// -----------------------------------------------------------------------------

void compute_integrity(const uint8_t * header,
                       const uint8_t * meta, size_t meta_len,
                       const uint8_t * payload, size_t payload_len,
                       uint64_t & checksum_out, uint8_t sha_out[32]) {
    uint64_t h = kFnvOffsetBasis;
    h = fnv_feed(h, header, 48);
    h = fnv_feed(h, header + 56, 8);
    h = fnv_feed(h, header + 96, 32);
    h = fnv_feed(h, meta, meta_len);
    h = fnv_feed(h, payload, payload_len);
    checksum_out = h;

    std::vector<uint8_t> sha_in;
    sha_in.reserve(88 + meta_len + payload_len);
    sha_in.insert(sha_in.end(), header, header + 48);
    sha_in.insert(sha_in.end(), header + 56, header + 64);
    sha_in.insert(sha_in.end(), header + 96, header + 128);
    if (meta_len > 0) sha_in.insert(sha_in.end(), meta, meta + meta_len);
    if (payload_len > 0) sha_in.insert(sha_in.end(), payload, payload + payload_len);
    astr::astr_sha256(sha_in.empty() ? nullptr : sha_in.data(), sha_in.size(), sha_out);
}

void seal_wire(std::vector<uint8_t> & wire) {
    if (wire.size() < kStackHeaderBytes) return;
    uint8_t * hdr = wire.data();
    const uint32_t meta_len = load_u32(hdr + 20);
    const uint64_t payload_len = load_u64(hdr + 32);
    const size_t meta_off = kStackHeaderBytes;
    if (meta_len > kStackMaxMetaBytes ||
        meta_off + static_cast<size_t>(meta_len) > wire.size() ||
        payload_len > wire.size() ||
        meta_off + static_cast<size_t>(meta_len) + payload_len != wire.size()) {
        return;
    }
    const uint8_t * meta = hdr + meta_off;
    const uint8_t * payload = meta + meta_len;
    uint64_t csum = 0;
    uint8_t digest[32] = {};
    compute_integrity(hdr, meta, meta_len, payload,
                      static_cast<size_t>(payload_len), csum, digest);
    write_u64_at(hdr + 48, csum);
    std::memcpy(hdr + 64, digest, 32);
}

// -----------------------------------------------------------------------------
// KVEN byte wrapper (lossless: byte -> signed int8 offset by -128)
// -----------------------------------------------------------------------------

bool kven_wrap_bytes(const std::vector<uint8_t> & inner, std::vector<uint8_t> & out) {
    out.clear();
    if (inner.empty()) return false;
    if (inner.size() > static_cast<size_t>(kventropy::kKvEntropyHardMaxValues)) return false;
    std::vector<int8_t> vals(inner.size());
    for (size_t i = 0; i < inner.size(); ++i) {
        vals[i] = static_cast<int8_t>(static_cast<int>(inner[i]) - 128);
    }
    kventropy::KvEntropyConfig ec;
    ec.block_size = 128;
    ec.mode = kventropy::KvEntropyMode::Auto;
    if (!kventropy::kv_entropy_config_valid(ec)) return false;
    kventropy::KvEntropyStats est;
    const auto st = kventropy::kv_entropy_encode_int8(
            vals.data(), vals.size(), ec, out, &est);
    if (st != kventropy::KvEntropyStatus::Ok) {
        out.clear();
        return false;
    }
    return true;
}

bool kven_unwrap_bytes(const uint8_t * data, size_t len,
                       std::vector<uint8_t> & out) {
    out.clear();
    if (data == nullptr || len == 0) return false;
    kventropy::KvEntropyLimits limits;
    kventropy::KvEntropyStats est;
    std::vector<int32_t> vals;
    const auto st = kventropy::kv_entropy_decode(data, len, vals, &est, limits);
    if (st != kventropy::KvEntropyStatus::Ok) return false;
    if (est.kind != kventropy::KvEntropyValueKind::Int8) return false;
    out.reserve(vals.size());
    for (int32_t v : vals) {
        if (v < -128 || v > 127) {
            out.clear();
            return false;
        }
        out.push_back(static_cast<uint8_t>(v + 128));
    }
    return true;
}

// -----------------------------------------------------------------------------
// KQNT residual quantizer + KVEN container
// -----------------------------------------------------------------------------

constexpr size_t kKqntHeaderBytes = 32;
constexpr uint8_t kKqntMagic[4] = {'K', 'Q', 'N', 'T'};

bool encode_kven_quant_payload(const float * data, size_t n,
                               uint32_t block_size, uint8_t bits,
                               uint32_t kven_block_size,
                               std::vector<uint8_t> & payload,
                               uint64_t & quant_meta_bytes,
                               uint64_t & kven_bytes) {
    payload.clear();
    quant_meta_bytes = 0;
    kven_bytes = 0;
    if (data == nullptr || n == 0 || n > static_cast<size_t>(kStackMaxElements)) {
        return false;
    }
    if (block_size == 0 || block_size > kStackMaxBlockSize) return false;
    if (bits != 4u && bits != 8u) return false;
    if (kven_block_size == 0 ||
        kven_block_size > kventropy::kKvEntropyMaxBlockSize) return false;
    if (n > static_cast<size_t>(std::numeric_limits<uint32_t>::max())) return false;

    const int32_t qmax = (bits == 4u) ? 7 : 127;
    const uint32_t blocks =
            static_cast<uint32_t>((n + block_size - 1u) / block_size);
    std::vector<float> scales(blocks, 0.0f);
    std::vector<int8_t> codes(n, 0);

    for (uint32_t b = 0; b < blocks; ++b) {
        const size_t start = static_cast<size_t>(b) * block_size;
        const size_t count = std::min<size_t>(block_size, n - start);
        double max_abs = 0.0;
        for (size_t i = 0; i < count; ++i) {
            const double av = std::fabs(static_cast<double>(data[start + i]));
            if (av > max_abs) max_abs = av;
        }
        float scale = 0.0f;
        if (max_abs > 0.0) {
            scale = static_cast<float>(max_abs / static_cast<double>(qmax));
        }
        if (!std::isfinite(scale)) return false;
        scales[b] = scale;
        for (size_t i = 0; i < count; ++i) {
            int32_t q = 0;
            if (scale > 0.0f) {
                const double scaled =
                        static_cast<double>(data[start + i]) / static_cast<double>(scale);
                long long qr = static_cast<long long>(std::llround(scaled));
                if (qr < -qmax) qr = -qmax;
                if (qr > qmax) qr = qmax;
                q = static_cast<int32_t>(qr);
            }
            codes[start + i] = static_cast<int8_t>(q);
        }
    }

    kventropy::KvEntropyConfig ec;
    ec.block_size = kven_block_size;
    ec.mode = kventropy::KvEntropyMode::Auto;
    if (!kventropy::kv_entropy_config_valid(ec)) return false;
    std::vector<uint8_t> kven_wire;
    kventropy::KvEntropyStats est;
    kventropy::KvEntropyStatus st;
    if (bits == 4u) {
        st = kventropy::kv_entropy_encode_int4(codes.data(), codes.size(), ec,
                                               kven_wire, &est);
    } else {
        st = kventropy::kv_entropy_encode_int8(codes.data(), codes.size(), ec,
                                               kven_wire, &est);
    }
    if (st != kventropy::KvEntropyStatus::Ok) return false;
    if (kven_wire.size() > static_cast<size_t>(std::numeric_limits<uint32_t>::max())) {
        return false;
    }

    payload.assign(kKqntHeaderBytes, 0);
    std::memcpy(payload.data(), kKqntMagic, 4);
    payload[4] = bits;
    payload[5] = (bits == 4u) ? 1u : 0u; // kind: 0 int8, 1 int4
    const uint32_t scales_bytes = blocks * 4u;
    write_u32_at(payload.data() + 8, block_size);
    write_u32_at(payload.data() + 12, blocks);
    write_u32_at(payload.data() + 16, static_cast<uint32_t>(n));
    write_u32_at(payload.data() + 20, scales_bytes);
    write_u32_at(payload.data() + 24, static_cast<uint32_t>(kven_wire.size()));
    for (float s : scales) push_f32(payload, s);
    payload.insert(payload.end(), kven_wire.begin(), kven_wire.end());
    quant_meta_bytes = static_cast<uint64_t>(kKqntHeaderBytes) + scales_bytes;
    kven_bytes = kven_wire.size();
    return true;
}

StackStatus decode_kven_quant_payload(const uint8_t * p, size_t len,
                                      uint64_t expected_count,
                                      std::vector<float> & out) {
    out.clear();
    if (p == nullptr || len < kKqntHeaderBytes) return StackStatus::MalformedPayload;
    if (std::memcmp(p, kKqntMagic, 4) != 0) return StackStatus::MalformedPayload;
    const uint8_t bits = p[4];
    const uint8_t kind = p[5];
    if (bits != 4u && bits != 8u) return StackStatus::MalformedPayload;
    if (kind != ((bits == 4u) ? 1u : 0u)) return StackStatus::MalformedPayload;
    if (load_u16(p + 6) != 0 || load_u32(p + 28) != 0) {
        return StackStatus::MalformedPayload;
    }
    const uint32_t block_size = load_u32(p + 8);
    const uint32_t blocks = load_u32(p + 12);
    const uint32_t count = load_u32(p + 16);
    const uint32_t scales_bytes = load_u32(p + 20);
    const uint32_t kven_size = load_u32(p + 24);
    if (block_size == 0 || block_size > kStackMaxBlockSize) {
        return StackStatus::MalformedPayload;
    }
    if (count == 0 || static_cast<uint64_t>(count) != expected_count) {
        return StackStatus::MalformedPayload;
    }
    if (count > kStackMaxElements) return StackStatus::OverflowLimit;
    const uint32_t expect_blocks =
            (count + block_size - 1u) / block_size;
    if (blocks != expect_blocks) return StackStatus::MalformedPayload;
    if (scales_bytes != blocks * 4u) return StackStatus::MalformedPayload;
    if (kven_size < kventropy::kKvEntropyHeaderBytes +
                     kventropy::kKvEntropyTrailerBytes) {
        return StackStatus::MalformedPayload;
    }
    const uint64_t expect_len =
            static_cast<uint64_t>(kKqntHeaderBytes) + scales_bytes + kven_size;
    if (expect_len != static_cast<uint64_t>(len)) {
        return StackStatus::MalformedPayload;
    }
    std::vector<float> scales(blocks);
    for (uint32_t b = 0; b < blocks; ++b) {
        const float s = load_f32(p + kKqntHeaderBytes + static_cast<size_t>(b) * 4u);
        if (!std::isfinite(s) || s < 0.0f) return StackStatus::MalformedPayload;
        scales[b] = s;
    }
    const uint8_t * kven = p + kKqntHeaderBytes + scales_bytes;
    kventropy::KvEntropyLimits limits;
    kventropy::KvEntropyStats est;
    std::vector<int32_t> values;
    const auto st = kventropy::kv_entropy_decode(kven, kven_size, values, &est, limits);
    if (st != kventropy::KvEntropyStatus::Ok) return StackStatus::MalformedPayload;
    const kventropy::KvEntropyValueKind want_kind =
            (bits == 4u) ? kventropy::KvEntropyValueKind::Int4
                         : kventropy::KvEntropyValueKind::Int8;
    if (est.kind != want_kind) return StackStatus::MalformedPayload;
    if (values.size() != count) return StackStatus::MalformedPayload;
    const int32_t qmax = (bits == 4u) ? 7 : 127;
    out.resize(count);
    for (uint32_t i = 0; i < count; ++i) {
        const int32_t q = values[i];
        if (q < -qmax || q > qmax) return StackStatus::MalformedPayload;
        const double r = static_cast<double>(q) *
                         static_cast<double>(scales[i / block_size]);
        const float f = static_cast<float>(r);
        if (!std::isfinite(f)) return StackStatus::DecodeNonFinite;
        out[i] = f;
    }
    return StackStatus::Ok;
}

// -----------------------------------------------------------------------------
// Metrics / plan description
// -----------------------------------------------------------------------------

struct Metrics {
    double rel_frobenius = 0.0;
    double mae = 0.0;
    double max_abs = 0.0;
};

Metrics measure_metrics(const float * ref, const float * got, size_t n) {
    Metrics m;
    double se = 0.0;
    double sr = 0.0;
    double sum_abs = 0.0;
    double max_abs = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double a = static_cast<double>(ref[i]);
        const double b = static_cast<double>(got[i]);
        const double d = a - b;
        se += d * d;
        sr += a * a;
        const double ad = std::fabs(d);
        sum_abs += ad;
        if (ad > max_abs) max_abs = ad;
    }
    m.mae = (n == 0) ? 0.0 : sum_abs / static_cast<double>(n);
    m.max_abs = max_abs;
    if (sr > 0.0) {
        m.rel_frobenius = std::sqrt(se / sr);
    } else if (se == 0.0) {
        m.rel_frobenius = 0.0;
    } else {
        m.rel_frobenius = std::numeric_limits<double>::infinity();
    }
    return m;
}

struct PlanSpec {
    StackTopCodec top = StackTopCodec::Raw;
    StackFrontStage front = StackFrontStage::None;
    StackMidStage mid = StackMidStage::None;
    StackBackStage back = StackBackStage::None;
    uint32_t rank = 0;
    uint8_t bits = 0;
    uint32_t block_size = 0;
    uint32_t residual_tag = 0;
    bool lossless = false;
    bool fallback_used = false;
    bool wire_entropy = false;
    bool residual_present = false;
    bool head_shared = false;
    bool outlier_split = false;
    bool entropy_stage_used = false;
    uint64_t container_bytes = 0;
    uint64_t front_stage_bytes = 0;
    uint64_t mid_stage_bytes = 0;
    uint64_t entropy_stage_bytes = 0;
    double front_stage_rel_error = 0.0;
    std::string plan;
    std::string fallback_reason = "none";
    std::vector<uint8_t> payload;
};

std::string make_metadata(const PlanSpec & p) {
    std::string m = "kvstack/v1;plan=" + p.plan;
    m += ";top=";
    m += stack_top_codec_name(p.top);
    m += ";front=";
    m += stack_front_stage_name(p.front);
    m += ";mid=";
    m += stack_mid_stage_name(p.mid);
    m += ";back=";
    m += stack_back_stage_name(p.back);
    m += ";lossless=";
    m += p.lossless ? "1" : "0";
    m += ";fallback=";
    m += p.fallback_used ? "1" : "0";
    m += ";wire_entropy=";
    m += p.wire_entropy ? "1" : "0";
    m += ";rank=" + std::to_string(p.rank);
    m += ";bits=" + std::to_string(static_cast<unsigned>(p.bits));
    m += ";bs=" + std::to_string(p.block_size);
    m += ";res=" + std::to_string(p.residual_tag);
    m += ';';
    return m;
}

uint8_t plan_flags(const PlanSpec & p) {
    uint8_t flags = 0;
    if (p.lossless) flags |= kStackFlagLossless;
    if (p.fallback_used) flags |= kStackFlagFallback;
    if (p.wire_entropy) flags |= kStackFlagWireEntropy;
    if (p.head_shared) flags |= kStackFlagHeadShared;
    if (p.outlier_split) flags |= kStackFlagOutlierSplit;
    if (p.entropy_stage_used) flags |= kStackFlagEntropyStage;
    return flags;
}

std::vector<uint8_t> build_wire(uint32_t heads, uint32_t tokens, uint32_t dim,
                                const PlanSpec & p, double reported_rel_error) {
    std::vector<uint8_t> wire(kStackHeaderBytes, 0);
    std::memcpy(wire.data(), kStackMagic, 4);
    write_u16_at(wire.data() + 4, kStackWireVersion);
    wire[6] = static_cast<uint8_t>(p.top);
    wire[7] = plan_flags(p);
    write_u32_at(wire.data() + 8, heads);
    write_u32_at(wire.data() + 12, tokens);
    write_u32_at(wire.data() + 16, dim);
    const std::string meta = make_metadata(p);
    if (meta.size() > kStackMaxMetaBytes) return {};
    write_u32_at(wire.data() + 20, static_cast<uint32_t>(meta.size()));
    const uint64_t raw_bytes =
            static_cast<uint64_t>(heads) * tokens * dim * sizeof(float);
    write_u64_at(wire.data() + 24, raw_bytes);
    write_u64_at(wire.data() + 32, static_cast<uint64_t>(p.payload.size()));
    write_f64_at(wire.data() + 40, reported_rel_error);
    write_u64_at(wire.data() + 56, 0);
    write_u32_at(wire.data() + 108, 0);
    const uint64_t meta_digest = stack_fnv1a64(
            reinterpret_cast<const uint8_t *>(meta.data()), meta.size());
    write_u64_at(wire.data() + 112, meta_digest);
    write_u64_at(wire.data() + 120, 0);
    wire[96] = static_cast<uint8_t>(p.front);
    wire[97] = static_cast<uint8_t>(p.mid);
    wire[98] = static_cast<uint8_t>(p.back);
    wire[99] = p.bits;
    write_u16_at(wire.data() + 100, static_cast<uint16_t>(
            std::min<uint32_t>(p.rank, 0xFFFFu)));
    write_u16_at(wire.data() + 102, static_cast<uint16_t>(
            std::min<uint32_t>(p.block_size, 0xFFFFu)));
    write_u32_at(wire.data() + 104, p.residual_tag);
    wire.insert(wire.end(), meta.begin(), meta.end());
    wire.insert(wire.end(), p.payload.begin(), p.payload.end());
    seal_wire(wire);
    return wire;
}

// -----------------------------------------------------------------------------
// Inner codec decode helpers
// -----------------------------------------------------------------------------

StackStatus decode_astr_payload(const uint8_t * p, size_t len,
                                uint32_t heads, uint32_t tokens, uint32_t dim,
                                std::vector<float> & out) {
    out.clear();
    uint32_t rt = 0, rd = 0;
    astr::AstrStats st;
    const int32_t rc = astr::astr_kv_decompress(p, len, out, &rt, &rd, &st);
    if (rc != static_cast<int32_t>(astr::AstrStatus::Ok)) {
        return StackStatus::MalformedPayload;
    }
    const uint64_t rows_total = static_cast<uint64_t>(heads) * tokens;
    if (rows_total > std::numeric_limits<uint32_t>::max() ||
        rt != static_cast<uint32_t>(rows_total) || rd != dim) {
        out.clear();
        return StackStatus::DimensionMismatch;
    }
    if (out.size() != static_cast<size_t>(rows_total) * dim) {
        out.clear();
        return StackStatus::DimensionMismatch;
    }
    if (!all_finite(out)) {
        out.clear();
        return StackStatus::DecodeNonFinite;
    }
    return StackStatus::Ok;
}

StackStatus decode_kvql_payload(const uint8_t * p, size_t len,
                                size_t expected, std::vector<float> & out) {
    out.clear();
    kvquant::KvQuantStats st;
    const auto s = kvquant::kv_quant_decode(p, len, out, &st);
    if (s != kvquant::KvQuantStatus::Ok) return StackStatus::MalformedPayload;
    if (out.size() != expected) {
        out.clear();
        return StackStatus::DimensionMismatch;
    }
    if (!all_finite(out)) {
        out.clear();
        return StackStatus::DecodeNonFinite;
    }
    return StackStatus::Ok;
}

StackStatus decode_kvec_payload(const uint8_t * p, size_t len,
                                size_t expected, std::vector<float> & out) {
    out.clear();
    kvec::KvEcStats st;
    const auto s = kvec::kv_ec_decode(p, len, out, &st);
    if (s != kvec::KvEcStatus::Ok) return StackStatus::MalformedPayload;
    if (out.size() != expected) {
        out.clear();
        return StackStatus::DimensionMismatch;
    }
    if (!all_finite(out)) {
        out.clear();
        return StackStatus::DecodeNonFinite;
    }
    return StackStatus::Ok;
}

StackStatus decode_outlier_payload(const uint8_t * p, size_t len,
                                   uint32_t heads, uint32_t tokens, uint32_t dim,
                                   std::vector<float> & out) {
    out.clear();
    size_t rows = 0, width = 0;
    kvoutlier::KvOutlierStats st;
    const auto s = kvoutlier::kv_outlier_decode_block(p, len, out, rows, width, &st);
    if (s != kvoutlier::KvOutlierStatus::Ok) return StackStatus::MalformedPayload;
    const uint64_t rows_total = static_cast<uint64_t>(heads) * tokens;
    if (rows != rows_total || width != dim) {
        out.clear();
        return StackStatus::DimensionMismatch;
    }
    if (out.size() != rows_total * dim) {
        out.clear();
        return StackStatus::DimensionMismatch;
    }
    if (!all_finite(out)) {
        out.clear();
        return StackStatus::DecodeNonFinite;
    }
    return StackStatus::Ok;
}

StackStatus decode_headshare_payload(const uint8_t * p, size_t len,
                                     uint32_t heads, uint32_t tokens, uint32_t dim,
                                     std::vector<float> & out) {
    out.clear();
    uint32_t h = 0, t = 0, d = 0;
    kvshare::KvShareStats st;
    const int32_t rc = kvshare::kv_share_decompress(
            p, len, out, &h, &t, &d, &st);
    if (rc != static_cast<int32_t>(kvshare::KvShareStatus::Ok)) {
        return StackStatus::MalformedPayload;
    }
    if (h != heads || t != tokens || d != dim) {
        out.clear();
        return StackStatus::DimensionMismatch;
    }
    if (out.size() != static_cast<uint64_t>(heads) * tokens * dim) {
        out.clear();
        return StackStatus::DimensionMismatch;
    }
    if (!all_finite(out)) {
        out.clear();
        return StackStatus::DecodeNonFinite;
    }
    return StackStatus::Ok;
}

StackStatus decode_flat_raw_payload(const uint8_t * p, size_t len,
                                    size_t expected, std::vector<float> & out) {
    out.clear();
    if (len != expected * sizeof(float)) return StackStatus::MalformedPayload;
    out.resize(expected);
    for (size_t i = 0; i < expected; ++i) {
        const float f = load_f32(p + i * 4u);
        if (!std::isfinite(f)) {
            out.clear();
            return StackStatus::DecodeNonFinite;
        }
        out[i] = f;
    }
    return StackStatus::Ok;
}

StackStatus decode_split_payload_inner(const std::vector<uint8_t> & lowrank_wire,
                                       uint32_t heads, uint32_t tokens, uint32_t dim,
                                       uint8_t front_kind, uint8_t residual_tag,
                                       uint8_t residual_wrapped,
                                       const uint8_t * residual_ptr,
                                       size_t residual_len,
                                       std::vector<float> & out);

StackStatus decode_split_payload(const uint8_t * p, size_t len,
                                 uint32_t heads, uint32_t tokens, uint32_t dim,
                                 std::vector<float> & out) {
    out.clear();
    constexpr uint8_t kSpltMagic[4] = {'S', 'P', 'L', 'T'};
    if (p == nullptr || len < 16) return StackStatus::MalformedPayload;
    if (std::memcmp(p, kSpltMagic, 4) != 0) return StackStatus::MalformedPayload;
    const uint8_t front_kind = p[4];
    const uint8_t lowrank_storage = p[5];
    const uint8_t residual_tag = p[6];
    const uint8_t residual_wrapped = p[7];
    if (front_kind != 1u && front_kind != 2u) return StackStatus::MalformedPayload;
    if (lowrank_storage > 1u || residual_wrapped > 1u) {
        return StackStatus::MalformedPayload;
    }
    if (residual_tag > static_cast<uint8_t>(StackResidualTag::RawFloats)) {
        return StackStatus::MalformedPayload;
    }
    const uint32_t lowrank_len = load_u32(p + 8);
    const uint32_t residual_len = load_u32(p + 12);
    if (lowrank_len == 0) return StackStatus::MalformedPayload;
    if (static_cast<uint64_t>(16) + lowrank_len + residual_len != len) {
        return StackStatus::MalformedPayload;
    }
    const uint8_t * lowrank_ptr = p + 16;
    if (lowrank_storage == 1u) {
        std::vector<uint8_t> inner;
        if (!kven_unwrap_bytes(lowrank_ptr, lowrank_len, inner)) {
            return StackStatus::MalformedPayload;
        }
        return decode_split_payload_inner(inner, heads, tokens, dim, front_kind,
                                          residual_tag, residual_wrapped,
                                          p + 16 + lowrank_len, residual_len, out);
    }
    return decode_split_payload_inner(
            std::vector<uint8_t>(lowrank_ptr, lowrank_ptr + lowrank_len),
            heads, tokens, dim, front_kind, residual_tag, residual_wrapped,
            p + 16 + lowrank_len, residual_len, out);
}

StackStatus decode_split_payload_inner(const std::vector<uint8_t> & lowrank_wire,
                                       uint32_t heads, uint32_t tokens, uint32_t dim,
                                       uint8_t front_kind, uint8_t residual_tag,
                                       uint8_t residual_wrapped,
                                       const uint8_t * residual_ptr,
                                       size_t residual_len,
                                       std::vector<float> & out) {
    (void)front_kind;
    std::vector<float> base;
    const StackStatus bst = decode_headshare_payload(
            lowrank_wire.data(), lowrank_wire.size(), heads, tokens, dim, base);
    if (bst != StackStatus::Ok) return bst;
    const uint64_t elements = static_cast<uint64_t>(heads) * tokens * dim;
    if (elements == 0 || elements > kStackMaxElements) {
        return StackStatus::OverflowLimit;
    }
    std::vector<uint8_t> unwrapped_res;
    const uint8_t * rp = residual_ptr;
    size_t rlen = residual_len;
    if (residual_wrapped == 1u) {
        if (rlen == 0) return StackStatus::MalformedPayload;
        if (!kven_unwrap_bytes(residual_ptr, residual_len, unwrapped_res)) {
            return StackStatus::MalformedPayload;
        }
        rp = unwrapped_res.data();
        rlen = unwrapped_res.size();
    }
    std::vector<float> residual;
    switch (static_cast<StackResidualTag>(residual_tag)) {
        case StackResidualTag::Zero:
            if (residual_len != 0) return StackStatus::MalformedPayload;
            residual.assign(static_cast<size_t>(elements), 0.0f);
            break;
        case StackResidualTag::KvenQuant: {
            const StackStatus s = decode_kven_quant_payload(rp, rlen, elements, residual);
            if (s != StackStatus::Ok) return s;
            break;
        }
        case StackResidualTag::Kvql: {
            const StackStatus s = decode_kvql_payload(rp, rlen, elements, residual);
            if (s != StackStatus::Ok) return s;
            break;
        }
        case StackResidualTag::Kvec: {
            const StackStatus s = decode_kvec_payload(rp, rlen, elements, residual);
            if (s != StackStatus::Ok) return s;
            break;
        }
        case StackResidualTag::Astr: {
            const StackStatus s = decode_astr_payload(rp, rlen, heads, tokens, dim, residual);
            if (s != StackStatus::Ok) return s;
            break;
        }
        case StackResidualTag::Outlier: {
            const StackStatus s = decode_outlier_payload(rp, rlen, heads, tokens, dim, residual);
            if (s != StackStatus::Ok) return s;
            break;
        }
        case StackResidualTag::RawFloats: {
            const StackStatus s = decode_flat_raw_payload(rp, rlen, elements, residual);
            if (s != StackStatus::Ok) return s;
            break;
        }
        default:
            return StackStatus::MalformedPayload;
    }
    if (residual.size() != base.size()) return StackStatus::DimensionMismatch;
    out.resize(base.size());
    for (size_t i = 0; i < base.size(); ++i) {
        const float v = base[i] + residual[i];
        if (!std::isfinite(v)) {
            out.clear();
            return StackStatus::DecodeNonFinite;
        }
        out[i] = v;
    }
    return StackStatus::Ok;
}

struct DecodedInfo {
    uint8_t flags = 0;
    StackTopCodec top = StackTopCodec::Raw;
    StackFrontStage front = StackFrontStage::None;
    StackMidStage mid = StackMidStage::None;
    StackBackStage back = StackBackStage::None;
    uint8_t bits = 0;
    uint32_t rank = 0;
    uint32_t block_size = 0;
    uint32_t residual_tag = 0;
    uint64_t raw_bytes = 0;
    uint64_t payload_bytes = 0;
    uint64_t metadata_bytes = 0;
    uint64_t plan_digest = 0;
    double reported_rel_error = 0.0;
    std::string metadata;
};

// Header + metadata validation. Does not decode payload codecs.
StackStatus parse_header_checked(const uint8_t * wire, size_t wire_len,
                                 DecodedInfo * info,
                                 const uint8_t ** meta_out, size_t * meta_len_out,
                                 const uint8_t ** payload_out,
                                 size_t * payload_len_out) {
    if (wire == nullptr) return StackStatus::InvalidArgument;
    if (wire_len < kStackHeaderBytes) return StackStatus::TruncatedWire;
    if (std::memcmp(wire, kStackMagic, 4) != 0) return StackStatus::BadMagic;
    const uint16_t version = load_u16(wire + 4);
    if (version != kStackWireVersion) return StackStatus::UnsupportedVersion;
    const uint8_t top = wire[6];
    if (top > static_cast<uint8_t>(StackTopCodec::Split)) {
        return StackStatus::UnsupportedCodec;
    }
    const uint8_t flags = wire[7];
    if ((flags & static_cast<uint8_t>(~kStackKnownFlags)) != 0) {
        return StackStatus::MalformedHeader;
    }
    const uint32_t heads = load_u32(wire + 8);
    const uint32_t tokens = load_u32(wire + 12);
    const uint32_t dim = load_u32(wire + 16);
    const uint32_t meta_len = load_u32(wire + 20);
    const uint64_t raw_bytes = load_u64(wire + 24);
    const uint64_t payload_len = load_u64(wire + 32);
    const double reported_error = load_f64(wire + 40);
    const uint64_t reserved0 = load_u64(wire + 56);
    const uint8_t front = wire[96];
    const uint8_t mid = wire[97];
    const uint8_t back = wire[98];
    const uint8_t bits = wire[99];
    const uint16_t rank = load_u16(wire + 100);
    const uint16_t block_size = load_u16(wire + 102);
    const uint32_t residual_tag = load_u32(wire + 104);
    const uint32_t reserved1 = load_u32(wire + 108);
    const uint64_t plan_digest = load_u64(wire + 112);
    const uint64_t reserved2 = load_u64(wire + 120);

    if (heads == 0 || tokens == 0 || dim == 0) return StackStatus::MalformedHeader;
    if (heads > kStackMaxHeads || tokens > kStackMaxTokens || dim > kStackMaxDim) {
        return StackStatus::OverflowLimit;
    }
    const uint64_t elements = static_cast<uint64_t>(heads) * tokens * dim;
    if (elements == 0 || elements > kStackMaxElements) {
        return StackStatus::OverflowLimit;
    }
    const uint64_t expect_raw = elements * sizeof(float);
    if (raw_bytes != expect_raw) return StackStatus::MalformedHeader;
    if (meta_len == 0 || meta_len > kStackMaxMetaBytes) {
        return StackStatus::MalformedHeader;
    }
    if (payload_len > (1ULL << 31)) return StackStatus::OverflowLimit;
    if (reserved0 != 0 || reserved1 != 0 || reserved2 != 0) {
        return StackStatus::MalformedHeader;
    }
    if (front > static_cast<uint8_t>(StackFrontStage::HeadShare) ||
        mid > static_cast<uint8_t>(StackMidStage::KvenQuant) ||
        back > static_cast<uint8_t>(StackBackStage::OutlierSplit) ||
        residual_tag > static_cast<uint32_t>(StackResidualTag::RawFloats)) {
        return StackStatus::MalformedHeader;
    }
    if (rank > kStackMaxRank || block_size > kStackMaxBlockSize) {
        return StackStatus::MalformedHeader;
    }
    const uint64_t expect_len = static_cast<uint64_t>(kStackHeaderBytes) +
                                meta_len + payload_len;
    if (static_cast<uint64_t>(wire_len) < expect_len) {
        return StackStatus::TruncatedWire;
    }
    if (static_cast<uint64_t>(wire_len) > expect_len) {
        return StackStatus::TrailingData;
    }
    const uint8_t * meta = wire + kStackHeaderBytes;
    const uint8_t * payload = meta + meta_len;
    const uint64_t stored_csum = load_u64(wire + 48);
    uint8_t digest[32] = {};
    uint64_t calc_csum = 0;
    {
        uint64_t h = kFnvOffsetBasis;
        h = fnv_feed(h, wire, 48);
        h = fnv_feed(h, wire + 56, 8);
        h = fnv_feed(h, wire + 96, 32);
        h = fnv_feed(h, meta, meta_len);
        h = fnv_feed(h, payload, static_cast<size_t>(payload_len));
        calc_csum = h;

        std::vector<uint8_t> sha_in;
        sha_in.reserve(88 + meta_len + payload_len);
        sha_in.insert(sha_in.end(), wire, wire + 48);
        sha_in.insert(sha_in.end(), wire + 56, wire + 64);
        sha_in.insert(sha_in.end(), wire + 96, wire + 128);
        sha_in.insert(sha_in.end(), meta, meta + meta_len);
        if (payload_len > 0) {
            sha_in.insert(sha_in.end(), payload, payload + payload_len);
        }
        astr::astr_sha256(sha_in.empty() ? nullptr : sha_in.data(),
                          sha_in.size(), digest);
    }
    if (calc_csum != stored_csum) return StackStatus::ChecksumMismatch;
    if (std::memcmp(digest, wire + 64, 32) != 0) return StackStatus::ShaMismatch;

    const char kPrefix[] = "kvstack/v1;";
    if (meta_len < sizeof(kPrefix) - 1 ||
        std::memcmp(meta, kPrefix, sizeof(kPrefix) - 1) != 0) {
        return StackStatus::MalformedMetadata;
    }
    for (uint32_t i = 0; i < meta_len; ++i) {
        if (meta[i] < 0x20u || meta[i] > 0x7Eu) {
            return StackStatus::MalformedMetadata;
        }
    }
    if (stack_fnv1a64(meta, meta_len) != plan_digest) {
        return StackStatus::MalformedMetadata;
    }

    if (info != nullptr) {
        info->flags = flags;
        info->top = static_cast<StackTopCodec>(top);
        info->front = static_cast<StackFrontStage>(front);
        info->mid = static_cast<StackMidStage>(mid);
        info->back = static_cast<StackBackStage>(back);
        info->bits = bits;
        info->rank = rank;
        info->block_size = block_size;
        info->residual_tag = residual_tag;
        info->raw_bytes = raw_bytes;
        info->payload_bytes = payload_len;
        info->metadata_bytes = meta_len;
        info->plan_digest = plan_digest;
        info->reported_rel_error = reported_error;
        info->metadata.assign(reinterpret_cast<const char *>(meta), meta_len);
    }
    if (meta_out) *meta_out = meta;
    if (meta_len_out) *meta_len_out = meta_len;
    if (payload_out) *payload_out = payload;
    if (payload_len_out) *payload_len_out = static_cast<size_t>(payload_len);
    return StackStatus::Ok;
}

StackStatus decode_wire_payload_dispatch(const uint8_t * payload, size_t payload_len,
                                         uint32_t heads, uint32_t tokens,
                                         uint32_t dim, const DecodedInfo & info,
                                         std::vector<float> & out,
                                         uint32_t * out_heads, uint32_t * out_tokens,
                                         uint32_t * out_dim, DecodedInfo * info_out);

StackStatus decode_wire(const uint8_t * wire, size_t wire_len,
                       std::vector<float> & out,
                       uint32_t * out_heads, uint32_t * out_tokens, uint32_t * out_dim,
                       DecodedInfo * info_out) {
    out.clear();
    DecodedInfo info;
    const uint8_t * payload = nullptr;
    size_t payload_len = 0;
    StackStatus st = parse_header_checked(wire, wire_len, &info, nullptr, nullptr,
                                          &payload, &payload_len);
    if (st != StackStatus::Ok) return st;
    const uint32_t heads = load_u32(wire + 8);
    const uint32_t tokens = load_u32(wire + 12);
    const uint32_t dim = load_u32(wire + 16);

    if ((info.flags & kStackFlagWireEntropy) != 0) {
        if (info.top == StackTopCodec::Raw) return StackStatus::MalformedHeader;
        std::vector<uint8_t> unwrapped;
        if (!kven_unwrap_bytes(payload, payload_len, unwrapped)) {
            return StackStatus::MalformedPayload;
        }
        return decode_wire_payload_dispatch(
                unwrapped.data(), unwrapped.size(), heads, tokens, dim, info,
                out, out_heads, out_tokens, out_dim, info_out);
    }
    return decode_wire_payload_dispatch(
            payload, payload_len, heads, tokens, dim, info, out,
            out_heads, out_tokens, out_dim, info_out);
}

StackStatus decode_wire_payload_dispatch(const uint8_t * payload, size_t payload_len,
                                         uint32_t heads, uint32_t tokens,
                                         uint32_t dim, const DecodedInfo & info,
                                         std::vector<float> & out,
                                         uint32_t * out_heads, uint32_t * out_tokens,
                                         uint32_t * out_dim, DecodedInfo * info_out) {
    const uint64_t elements = static_cast<uint64_t>(heads) * tokens * dim;
    StackStatus st = StackStatus::Ok;
    switch (info.top) {
        case StackTopCodec::Raw:
            if ((info.flags & kStackFlagLossless) == 0) {
                return StackStatus::MalformedHeader;
            }
            st = decode_flat_raw_payload(payload, payload_len,
                                         static_cast<size_t>(elements), out);
            break;
        case StackTopCodec::Astr:
            st = decode_astr_payload(payload, payload_len, heads, tokens, dim, out);
            break;
        case StackTopCodec::Kvql:
            st = decode_kvql_payload(payload, payload_len,
                                     static_cast<size_t>(elements), out);
            break;
        case StackTopCodec::Kvec:
            st = decode_kvec_payload(payload, payload_len,
                                     static_cast<size_t>(elements), out);
            break;
        case StackTopCodec::Outlier:
            st = decode_outlier_payload(payload, payload_len, heads, tokens, dim, out);
            break;
        case StackTopCodec::HeadShare:
            st = decode_headshare_payload(payload, payload_len,
                                          heads, tokens, dim, out);
            break;
        case StackTopCodec::KvenQuant:
            st = decode_kven_quant_payload(payload, payload_len, elements, out);
            break;
        case StackTopCodec::Split:
            st = decode_split_payload(payload, payload_len,
                                      heads, tokens, dim, out);
            break;
        default:
            return StackStatus::UnsupportedCodec;
    }
    if (st != StackStatus::Ok) {
        out.clear();
        return st;
    }
    if (out.size() != elements) {
        out.clear();
        return StackStatus::DimensionMismatch;
    }
    if (!all_finite(out)) {
        out.clear();
        return StackStatus::DecodeNonFinite;
    }
    if (out_heads) *out_heads = heads;
    if (out_tokens) *out_tokens = tokens;
    if (out_dim) *out_dim = dim;
    if (info_out) *info_out = info;
    return StackStatus::Ok;
}

// -----------------------------------------------------------------------------
// Split payload construction
// -----------------------------------------------------------------------------

std::vector<uint8_t> build_split_payload(bool head_share_front,
                                         bool lowrank_wrapped,
                                         StackResidualTag residual_tag,
                                         bool residual_wrapped,
                                         const std::vector<uint8_t> & lowrank,
                                         const std::vector<uint8_t> & residual) {
    std::vector<uint8_t> out;
    out.reserve(16 + lowrank.size() + residual.size());
    const char magic[4] = {'S', 'P', 'L', 'T'};
    out.insert(out.end(), magic, magic + 4);
    out.push_back(head_share_front ? 2u : 1u);
    out.push_back(lowrank_wrapped ? 1u : 0u);
    out.push_back(static_cast<uint8_t>(residual_tag));
    out.push_back(residual_wrapped ? 1u : 0u);
    push_u32(out, static_cast<uint32_t>(lowrank.size()));
    push_u32(out, static_cast<uint32_t>(residual.size()));
    out.insert(out.end(), lowrank.begin(), lowrank.end());
    out.insert(out.end(), residual.begin(), residual.end());
    return out;
}

// -----------------------------------------------------------------------------
// Search evaluation
// -----------------------------------------------------------------------------

struct SearchState {
    const StackConfig * cfg = nullptr;
    const float * input = nullptr;
    uint32_t heads = 0;
    uint32_t tokens = 0;
    uint32_t dim = 0;
    uint64_t elements = 0;
    uint64_t raw_bytes = 0;
    StackStats * stats = nullptr;

    bool have_best = false;
    PlanSpec best_plan;
    std::vector<uint8_t> best_wire;
    Metrics best_metrics;
    double best_bytes = 0.0;

    bool any_error_ok = false;
    bool any_byte_ok = false;
    bool any_ratio_ok = false;
    bool any_decode_ok = false;
    bool any_compressed_feasible = false;

    void evaluate(const PlanSpec & plan) {
        if (stats->candidates_evaluated >= cfg->max_candidates) return;
        ++stats->candidates_evaluated;
        std::vector<uint8_t> wire = build_wire(heads, tokens, dim, plan, 0.0);
        if (wire.empty()) {
            StackCandidateRecord rec;
            rec.plan = plan.plan;
            rec.top_codec = plan.top;
            rec.front_stage = plan.front;
            rec.mid_stage = plan.mid;
            rec.back_stage = plan.back;
            rec.wire_entropy = plan.wire_entropy;
            rec.lossless = plan.lossless;
            rec.feasible = false;
            rec.status_reason = stack_status_reason(StackStatus::EncodeFailed);
            rec.rank = plan.rank;
            rec.bits = plan.bits;
            rec.block_size = plan.block_size;
            rec.residual_tag = plan.residual_tag;
            stats->candidates.push_back(rec);
            return;
        }
        std::vector<float> recon;
        const StackStatus dst = decode_wire(wire.data(), wire.size(), recon,
                                            nullptr, nullptr, nullptr, nullptr);
        StackCandidateRecord rec;
        rec.plan = plan.plan;
        rec.top_codec = plan.top;
        rec.front_stage = plan.front;
        rec.mid_stage = plan.mid;
        rec.back_stage = plan.back;
        rec.wire_entropy = plan.wire_entropy;
        rec.lossless = plan.lossless;
        rec.rank = plan.rank;
        rec.bits = plan.bits;
        rec.block_size = plan.block_size;
        rec.residual_tag = plan.residual_tag;
        rec.wire_bytes = wire.size();
        rec.payload_bytes = static_cast<uint64_t>(wire.size()) -
                            (kStackHeaderBytes + make_metadata(plan).size());

        double rel = std::numeric_limits<double>::infinity();
        Metrics m;
        if (dst == StackStatus::Ok && recon.size() == elements) {
            any_decode_ok = true;
            m = measure_metrics(input, recon.data(), static_cast<size_t>(elements));
            rel = m.rel_frobenius;
            write_f64_at(wire.data() + 40, rel);
            seal_wire(wire);
        } else {
            rec.status_reason = stack_status_reason(
                    dst == StackStatus::Ok ? StackStatus::MalformedPayload : dst);
            rec.rel_frobenius_error = rel;
            stats->candidates.push_back(rec);
            return;
        }
        const double ratio =
                static_cast<double>(raw_bytes) / static_cast<double>(wire.size());
        bool err_ok = false;
        if (cfg->max_rel_error == 0.0) {
            err_ok = (m.max_abs == 0.0 && rel == 0.0);
        } else {
            err_ok = std::isfinite(rel) &&
                     rel <= cfg->max_rel_error + 1e-12;
        }
        const bool byte_ok = (cfg->max_wire_bytes == 0) ||
                             (wire.size() <= cfg->max_wire_bytes);
        const bool ratio_ok = (cfg->min_compression_ratio <= 0.0) ||
                              (ratio + 1e-12 >= cfg->min_compression_ratio);
        if (err_ok) any_error_ok = true;
        if (byte_ok) any_byte_ok = true;
        if (ratio_ok) any_ratio_ok = true;
        const bool feasible = err_ok && byte_ok && ratio_ok;
        rec.feasible = feasible;
        rec.rel_frobenius_error = rel;
        rec.compression_ratio = ratio;
        rec.status_reason = feasible ? "OK"
                : (!err_ok ? stack_status_reason(StackStatus::ErrorBudgetUnsatisfiable)
                           : (!byte_ok ? stack_status_reason(StackStatus::ByteBudgetUnsatisfiable)
                                       : stack_status_reason(StackStatus::TargetRatioUnsatisfiable)));
        stats->candidates.push_back(rec);
        if (!feasible) return;
        if (plan.top != StackTopCodec::Raw) any_compressed_feasible = true;
        ++stats->candidates_feasible;
        bool better = false;
        if (!have_best) {
            better = true;
        } else if (wire.size() < best_wire.size()) {
            better = true;
        } else if (wire.size() == best_wire.size()) {
            if (rel < best_metrics.rel_frobenius - 1e-15) {
                better = true;
            } else if (std::fabs(rel - best_metrics.rel_frobenius) <= 1e-15 &&
                       plan.plan < best_plan.plan) {
                better = true;
            }
        }
        if (better) {
            have_best = true;
            best_plan = plan;
            best_wire = std::move(wire);
            best_metrics = m;
            best_bytes = static_cast<double>(best_wire.size());
        }
    }
};

} // namespace

// -----------------------------------------------------------------------------
// Public names / status
// -----------------------------------------------------------------------------

const char * stack_status_reason(StackStatus status) {
    switch (status) {
        case StackStatus::Ok:                       return "OK";
        case StackStatus::InvalidArgument:          return "NODATA:invalid-argument";
        case StackStatus::InvalidConfig:            return "NODATA:invalid-config";
        case StackStatus::EmptyInput:               return "NODATA:empty-input";
        case StackStatus::ShapeMismatch:            return "NODATA:shape-mismatch";
        case StackStatus::NonFiniteInput:           return "NODATA:non-finite-input";
        case StackStatus::OverflowLimit:            return "RED:overflow-limit";
        case StackStatus::ErrorBudgetUnsatisfiable: return "NODATA:error-budget-unsatisfiable";
        case StackStatus::ByteBudgetUnsatisfiable:  return "NODATA:byte-budget-unsatisfiable";
        case StackStatus::TargetRatioUnsatisfiable: return "NODATA:target-ratio-unsatisfiable";
        case StackStatus::TruncatedWire:            return "RED:truncated-wire";
        case StackStatus::BadMagic:                 return "RED:bad-magic";
        case StackStatus::UnsupportedVersion:       return "RED:unsupported-version";
        case StackStatus::UnsupportedCodec:         return "RED:unsupported-codec";
        case StackStatus::MalformedHeader:          return "RED:malformed-header";
        case StackStatus::MalformedMetadata:        return "RED:malformed-metadata";
        case StackStatus::PayloadSizeMismatch:      return "RED:payload-size-mismatch";
        case StackStatus::TrailingData:             return "RED:trailing-data";
        case StackStatus::ChecksumMismatch:         return "RED:checksum-mismatch";
        case StackStatus::ShaMismatch:              return "RED:sha256-mismatch";
        case StackStatus::MalformedPayload:         return "RED:malformed-payload";
        case StackStatus::DecodeFailed:             return "RED:decode-failed";
        case StackStatus::DecodeNonFinite:          return "RED:decode-non-finite";
        case StackStatus::DimensionMismatch:        return "RED:dimension-mismatch";
        case StackStatus::EncodeFailed:             return "RED:encode-failed";
    }
    return "RED:unknown-status";
}

const char * stack_execution_class() {
    return "CLASSICAL-CPU:no-quantum:clean-room-kv-compression-stack";
}

const char * stack_scope_note() {
    return "SYNTHETIC-PROOF-OBLIGATION:classical-cpu-composed-kv-codec";
}

const char * stack_top_codec_name(StackTopCodec codec) {
    switch (codec) {
        case StackTopCodec::Raw:       return "raw";
        case StackTopCodec::Astr:      return "astr";
        case StackTopCodec::Kvql:      return "kvql";
        case StackTopCodec::Kvec:      return "kvec";
        case StackTopCodec::Outlier:   return "outlier";
        case StackTopCodec::HeadShare: return "headshare";
        case StackTopCodec::KvenQuant: return "kvenquant";
        case StackTopCodec::Split:     return "split";
    }
    return "invalid";
}

const char * stack_front_stage_name(StackFrontStage stage) {
    switch (stage) {
        case StackFrontStage::None:      return "none";
        case StackFrontStage::Svd:       return "svd";
        case StackFrontStage::HeadShare: return "headshare";
    }
    return "invalid";
}

const char * stack_mid_stage_name(StackMidStage stage) {
    switch (stage) {
        case StackMidStage::None:      return "none";
        case StackMidStage::Astr:      return "astr";
        case StackMidStage::Kvql:      return "kvql";
        case StackMidStage::Kvec:      return "kvec";
        case StackMidStage::Outlier:   return "outlier";
        case StackMidStage::KvenQuant: return "kvenquant";
    }
    return "invalid";
}

const char * stack_back_stage_name(StackBackStage stage) {
    switch (stage) {
        case StackBackStage::None:         return "none";
        case StackBackStage::KvenEntropy:  return "kven_entropy";
        case StackBackStage::WireEntropy:  return "wire_entropy";
        case StackBackStage::OutlierSplit: return "outlier_split";
    }
    return "invalid";
}

const char * stack_residual_tag_name(StackResidualTag tag) {
    switch (tag) {
        case StackResidualTag::Zero:      return "zero";
        case StackResidualTag::KvenQuant: return "kvenquant";
        case StackResidualTag::Kvql:      return "kvql";
        case StackResidualTag::Kvec:      return "kvec";
        case StackResidualTag::Astr:      return "astr";
        case StackResidualTag::Outlier:   return "outlier";
        case StackResidualTag::RawFloats: return "rawf32";
    }
    return "invalid";
}

// -----------------------------------------------------------------------------
// Hashing
// -----------------------------------------------------------------------------

uint64_t stack_fnv1a64(const uint8_t * data, size_t len) {
    return fnv_feed(kFnvOffsetBasis, data, len);
}

void stack_sha256(const uint8_t * data, size_t len, uint8_t out[32]) {
    astr::astr_sha256(data, len, out);
}

std::string stack_digest_hex(const uint8_t digest[32]) {
    static const char * hex = "0123456789abcdef";
    std::string s;
    s.reserve(64);
    for (int i = 0; i < 32; ++i) {
        s.push_back(hex[(digest[i] >> 4) & 0x0Fu]);
        s.push_back(hex[digest[i] & 0x0Fu]);
    }
    return s;
}

std::string stack_sha256_hex(const uint8_t * data, size_t len) {
    uint8_t digest[32] = {};
    stack_sha256(data, len, digest);
    return stack_digest_hex(digest);
}

// -----------------------------------------------------------------------------
// Config validation / canonical digest
// -----------------------------------------------------------------------------

bool stack_config_valid(const StackConfig & cfg, std::string * reason) {
    auto fail = [reason](const char * why) -> bool {
        if (reason != nullptr) *reason = std::string("NODATA:") + why;
        return false;
    };
    if (!std::isfinite(cfg.max_rel_error) ||
        cfg.max_rel_error < 0.0 || cfg.max_rel_error > 1.0) {
        return fail("invalid-max-rel-error");
    }
    if (!std::isfinite(cfg.min_compression_ratio) ||
        cfg.min_compression_ratio < 0.0) {
        return fail("invalid-min-compression-ratio");
    }
    if (cfg.max_rank == 0 || cfg.max_rank > kStackMaxRank) {
        return fail("invalid-max-rank");
    }
    if (cfg.max_candidates == 0 || cfg.max_candidates > 10000u) {
        return fail("invalid-max-candidates");
    }
    if (cfg.bits_ladder.empty() || cfg.bits_ladder.size() > 32) {
        return fail("invalid-bits-ladder");
    }
    for (uint8_t b : cfg.bits_ladder) {
        if (b != 4u && b != 8u && (b < 2u || b > 16u)) {
            return fail("invalid-bits-ladder-entry");
        }
    }
    if (cfg.block_sizes.empty() || cfg.block_sizes.size() > 32) {
        return fail("invalid-block-sizes");
    }
    for (uint32_t bs : cfg.block_sizes) {
        if (bs == 0 || bs > kStackMaxBlockSize) return fail("invalid-block-size");
    }
    if (cfg.entropy_block_sizes.empty() || cfg.entropy_block_sizes.size() > 16) {
        return fail("invalid-entropy-block-sizes");
    }
    for (uint32_t bs : cfg.entropy_block_sizes) {
        if (bs == 0 || bs > kStackMaxBlockSize) return fail("invalid-entropy-block-size");
    }
    if (cfg.outlier_k_ladder.empty() || cfg.outlier_k_ladder.size() > 32) {
        return fail("invalid-outlier-k-ladder");
    }
    for (uint32_t k : cfg.outlier_k_ladder) {
        if (k == 0 || k > 4096u) return fail("invalid-outlier-k");
    }
    if (cfg.rank_ladder.size() > 32) return fail("invalid-rank-ladder");
    for (uint32_t r : cfg.rank_ladder) {
        if (r == 0 || r > kStackMaxRank) return fail("invalid-rank-ladder-entry");
    }
    if (reason != nullptr) reason->clear();
    return true;
}

std::string stack_config_canonical(const StackConfig & cfg) {
    auto u8vec = [](const std::vector<uint8_t> & v) {
        std::string s;
        for (size_t i = 0; i < v.size(); ++i) {
            if (i) s += ',';
            s += std::to_string(static_cast<unsigned>(v[i]));
        }
        return s;
    };
    auto u32vec = [](const std::vector<uint32_t> & v) {
        std::string s;
        for (size_t i = 0; i < v.size(); ++i) {
            if (i) s += ',';
            s += std::to_string(v[i]);
        }
        return s;
    };
    std::string s = "kvstack-config/v1";
    s += ";max_rel_error=" + std::to_string(cfg.max_rel_error);
    s += ";max_wire_bytes=" + std::to_string(cfg.max_wire_bytes);
    s += ";min_ratio=" + std::to_string(cfg.min_compression_ratio);
    s += ";lossless_fallback=" + std::string(cfg.lossless_fallback ? "1" : "0");
    s += ";force_lossless=" + std::string(cfg.force_lossless ? "1" : "0");
    s += ";astr=" + std::string(cfg.enable_astr ? "1" : "0");
    s += ";kvql=" + std::string(cfg.enable_kvql ? "1" : "0");
    s += ";kvec=" + std::string(cfg.enable_kvec ? "1" : "0");
    s += ";outlier=" + std::string(cfg.enable_outlier ? "1" : "0");
    s += ";head_share=" + std::string(cfg.enable_head_share ? "1" : "0");
    s += ";kven_quant=" + std::string(cfg.enable_kven_quant ? "1" : "0");
    s += ";split=" + std::string(cfg.enable_split ? "1" : "0");
    s += ";wire_entropy=" + std::string(cfg.enable_wire_entropy ? "1" : "0");
    s += ";bits=" + u8vec(cfg.bits_ladder);
    s += ";ranks=" + u32vec(cfg.rank_ladder);
    s += ";blocks=" + u32vec(cfg.block_sizes);
    s += ";entropy_blocks=" + u32vec(cfg.entropy_block_sizes);
    s += ";outlier_k=" + u32vec(cfg.outlier_k_ladder);
    s += ";max_rank=" + std::to_string(cfg.max_rank);
    s += ";max_candidates=" + std::to_string(cfg.max_candidates);
    s += ";seed=" + std::to_string(cfg.seed);
    return s;
}

uint64_t stack_config_digest(const StackConfig & cfg) {
    const std::string s = stack_config_canonical(cfg);
    return stack_fnv1a64(reinterpret_cast<const uint8_t *>(s.data()), s.size());
}

// -----------------------------------------------------------------------------
// Compress (single + multi-head)
// -----------------------------------------------------------------------------

namespace {

void fill_decode_stats(const StackStats * prev, StackStats & out,
                       const DecodedInfo & info, uint32_t heads,
                       uint32_t tokens, uint32_t dim, uint64_t wire_bytes,
                       const std::vector<uint8_t> & wire) {
    out = StackStats{};
    if (prev) {
        // Preserve nothing from a previous caller buffer; stats are fresh.
    }
    out.heads = heads;
    out.tokens = tokens;
    out.dim = dim;
    out.raw_bytes = info.raw_bytes;
    out.wire_bytes = wire_bytes;
    out.header_bytes = kStackHeaderBytes;
    out.metadata_bytes = info.metadata_bytes;
    out.envelope_bytes = kStackHeaderBytes + info.metadata_bytes;
    out.payload_bytes = info.payload_bytes;
    out.container_bytes = 0;
    out.front_stage_bytes = 0;
    out.mid_stage_bytes = 0;
    out.entropy_stage_bytes = 0;
    out.compression_ratio = wire_bytes == 0 ? 0.0
            : static_cast<double>(info.raw_bytes) / static_cast<double>(wire_bytes);
    out.memory_ratio = info.raw_bytes == 0 ? 1.0
            : static_cast<double>(wire_bytes) / static_cast<double>(info.raw_bytes);
    out.error_measured = false;
    out.lossless = (info.flags & kStackFlagLossless) != 0;
    out.fallback_used = (info.flags & kStackFlagFallback) != 0;
    out.wire_entropy_wrapped = (info.flags & kStackFlagWireEntropy) != 0;
    out.residual_present = info.residual_tag != 0;
    out.head_shared = (info.flags & kStackFlagHeadShared) != 0;
    out.outlier_split = (info.flags & kStackFlagOutlierSplit) != 0;
    out.entropy_stage_used = (info.flags & kStackFlagEntropyStage) != 0;
    out.top_codec = info.top;
    out.front_stage = info.front;
    out.mid_stage = info.mid;
    out.back_stage = info.back;
    out.rank = info.rank;
    out.bits = info.bits;
    out.block_size = info.block_size;
    out.residual_tag = info.residual_tag;
    out.plan_digest = info.plan_digest;
    // Extract plan= token from metadata for convenience.
    const std::string & m = info.metadata;
    const std::string key = "plan=";
    const size_t pos = m.find(key);
    if (pos != std::string::npos) {
        const size_t start = pos + key.size();
        size_t end = m.find(';', start);
        if (end == std::string::npos) end = m.size();
        out.plan = m.substr(start, end - start);
    }
    uint8_t digest[32] = {};
    stack_sha256(wire.empty() ? nullptr : wire.data(), wire.size(), digest);
    out.receipt_sha256 = stack_digest_hex(digest);
    std::string rc = "kvstack-receipt/v1";
    rc += ";valid=1;top=";
    rc += stack_top_codec_name(info.top);
    rc += ";heads=" + std::to_string(heads);
    rc += ";tokens=" + std::to_string(tokens);
    rc += ";dim=" + std::to_string(dim);
    rc += ";wire=" + std::to_string(wire_bytes);
    rc += ";payload=" + std::to_string(info.payload_bytes);
    rc += ";raw=" + std::to_string(info.raw_bytes);
    rc += ";sha256=" + out.receipt_sha256;
    out.receipt_canonical = rc;
}

StackStatus run_search(const float * blocks, uint32_t heads, uint32_t tokens,
                       uint32_t dim, const StackConfig & cfg,
                       std::vector<uint8_t> & out, StackStats * stats) {
    const uint64_t elements =
            static_cast<uint64_t>(heads) * tokens * dim;
    const uint64_t raw_bytes = elements * sizeof(float);
    const uint64_t rows_total = static_cast<uint64_t>(heads) * tokens;

    SearchState ss;
    ss.cfg = &cfg;
    ss.input = blocks;
    ss.heads = heads;
    ss.tokens = tokens;
    ss.dim = dim;
    ss.elements = elements;
    ss.raw_bytes = raw_bytes;
    ss.stats = stats;
    stats->heads = heads;
    stats->tokens = tokens;
    stats->dim = dim;
    stats->raw_bytes = raw_bytes;
    stats->header_bytes = kStackHeaderBytes;
    stats->candidates.clear();

    auto add_wrapped_variant = [&](const PlanSpec & base) {
        if (!cfg.enable_wire_entropy) return;
        if (base.wire_entropy) return;
        if (base.top == StackTopCodec::Raw ||
            base.top == StackTopCodec::Split ||
            base.top == StackTopCodec::KvenQuant) {
            return;
        }
        if (base.payload.empty() ||
            base.payload.size() > static_cast<size_t>(kventropy::kKvEntropyHardMaxValues)) {
            return;
        }
        std::vector<uint8_t> wrapped;
        if (!kven_wrap_bytes(base.payload, wrapped)) return;
        if (wrapped.size() >= base.payload.size()) return;
        PlanSpec q = base;
        q.payload = std::move(wrapped);
        q.wire_entropy = true;
        q.entropy_stage_used = true;
        q.back = StackBackStage::WireEntropy;
        q.entropy_stage_bytes = q.payload.size();
        q.plan = base.plan + "+kvenwire";
        ss.evaluate(q);
    };

    auto evaluate_standalone = [&](PlanSpec p, bool allow_wrap) {
        ss.evaluate(p);
        if (allow_wrap) add_wrapped_variant(p);
    };

    // ---- Raw exact fallback ------------------------------------------------
    const bool raw_allowed = cfg.force_lossless || cfg.lossless_fallback;
    if (raw_allowed) {
        PlanSpec p;
        p.top = StackTopCodec::Raw;
        p.lossless = true;
        p.fallback_used = true;
        p.fallback_reason = cfg.force_lossless ? "forced-lossless"
                                               : "lossless-raw-fallback";
        p.plan = cfg.force_lossless ? "raw_forced_lossless" : "raw_lossless";
        p.payload.reserve(static_cast<size_t>(raw_bytes));
        for (uint64_t i = 0; i < elements; ++i) {
            push_f32(p.payload, blocks[i]);
        }
        ss.evaluate(p);
    }

    if (cfg.force_lossless) {
        // Force-lossless skips every lossy/composed search.
    } else {
        // ---- ASTR standalone ----------------------------------------------
        if (cfg.enable_astr && rows_total <= astr::kAstrMaxTokens &&
            dim <= astr::kAstrMaxDim) {
            astr::AstrConfig ac;
            const uint32_t min_dim =
                    std::min<uint32_t>(static_cast<uint32_t>(rows_total), dim);
            ac.max_rank = std::min(cfg.max_rank, min_dim);
            ac.min_rank = 0;
            ac.enforce_error_budget = true;
            ac.max_rel_error = cfg.max_rel_error;
            ac.lossless_fallback = false;
            ac.lossless_on_outlier_or_high_entropy = false;
            ac.bit_ladder.clear();
            ac.bit_ladder.push_back(0u);
            for (uint8_t b : sorted_unique_u8(cfg.bits_ladder)) {
                if (b >= 2u && b <= 8u) ac.bit_ladder.push_back(b);
            }
            if (ac.bit_ladder.size() > 16) ac.bit_ladder.resize(16);
            for (uint32_t bs : sorted_unique_u32(cfg.block_sizes)) {
                if (bs == 8u || bs == 16u || bs == 32u || bs == 64u) {
                    ac.block_sizes.push_back(bs);
                }
            }
            if (ac.block_sizes.size() > 16) ac.block_sizes.resize(16);
            if (ac.max_rank > 0 && !ac.block_sizes.empty() &&
                astr::astr_config_valid(ac)) {
                std::vector<uint8_t> inner;
                astr::AstrStats astats;
                const int32_t rc = astr::astr_kv_compress(
                        blocks, static_cast<uint32_t>(rows_total), dim, nullptr,
                        ac, inner, &astats);
                if (rc == static_cast<int32_t>(astr::AstrStatus::Ok) &&
                    !inner.empty()) {
                    PlanSpec p;
                    p.top = StackTopCodec::Astr;
                    p.mid = StackMidStage::Astr;
                    p.rank = astats.rank_used;
                    p.bits = astats.bits_used;
                    p.block_size = astats.block_size;
                    p.mid_stage_bytes = inner.size();
                    p.lossless = astats.lossless;
                    p.plan = "astr_r" + std::to_string(p.rank) +
                             "_b" + std::to_string(static_cast<unsigned>(p.bits)) +
                             "_bs" + std::to_string(p.block_size);
                    p.payload = std::move(inner);
                    evaluate_standalone(p, true);
                }
            }
        }

        // ---- KVQL standalone ----------------------------------------------
        if (cfg.enable_kvql) {
            const std::vector<uint8_t> bits_list = sorted_unique_u8(cfg.bits_ladder);
            const std::vector<uint32_t> bs_list = sorted_unique_u32(cfg.block_sizes);
            for (uint32_t bs : bs_list) {
                if (!is_power_of_two(bs)) continue;
                for (uint8_t bits : bits_list) {
                    if (bits < 2u || bits > 16u) continue;
                    kvquant::KvQuantConfig qc;
                    qc.block_size = bs;
                    qc.bits = bits;
                    qc.mode = kvquant::KvQuantMode::Symmetric;
                    qc.rotate = true;
                    qc.lossless_raw = false;
                    if (!kvquant::kv_quant_config_valid(qc)) continue;
                    std::vector<uint8_t> inner;
                    kvquant::KvQuantStats qst;
                    const auto st = kvquant::kv_quant_encode(
                            blocks, static_cast<size_t>(elements), qc, inner, &qst);
                    if (st != kvquant::KvQuantStatus::Ok || inner.empty()) continue;
                    PlanSpec p;
                    p.top = StackTopCodec::Kvql;
                    p.mid = StackMidStage::Kvql;
                    p.bits = bits;
                    p.block_size = bs;
                    p.mid_stage_bytes = inner.size();
                    p.plan = "kvql_b" + std::to_string(static_cast<unsigned>(bits)) +
                             "_bs" + std::to_string(bs);
                    p.payload = std::move(inner);
                    evaluate_standalone(p, true);
                }
            }
        }

        // ---- KVEC standalone ----------------------------------------------
        if (cfg.enable_kvec) {
            const std::vector<uint8_t> bits_list = sorted_unique_u8(cfg.bits_ladder);
            const std::vector<uint32_t> bs_list = sorted_unique_u32(cfg.block_sizes);
            for (uint32_t bs : bs_list) {
                for (uint8_t bits : bits_list) {
                    if (bits < 2u || bits > 16u) continue;
                    kvec::KvEcConfig ec;
                    ec.block_size = bs;
                    ec.bits = bits;
                    ec.gain = 1.0f;
                    ec.decay = 1.0f;
                    ec.dither = false;
                    ec.lossless_raw = false;
                    ec.auto_fallback = true;
                    ec.integer_fast_path = true;
                    if (!kvec::kv_ec_config_valid(ec)) continue;
                    std::vector<uint8_t> inner;
                    kvec::KvEcStats est;
                    const auto st = kvec::kv_ec_encode(
                            blocks, static_cast<size_t>(elements), ec, inner, &est);
                    if (st != kvec::KvEcStatus::Ok || inner.empty()) continue;
                    PlanSpec p;
                    p.top = StackTopCodec::Kvec;
                    p.mid = StackMidStage::Kvec;
                    p.bits = bits;
                    p.block_size = bs;
                    p.mid_stage_bytes = inner.size();
                    p.plan = "kvec_b" + std::to_string(static_cast<unsigned>(bits)) +
                             "_bs" + std::to_string(bs);
                    p.payload = std::move(inner);
                    evaluate_standalone(p, true);
                }
            }
        }

        // ---- KVOC outlier standalone --------------------------------------
        if (cfg.enable_outlier) {
            const std::vector<uint32_t> bs_list = sorted_unique_u32(cfg.block_sizes);
            const std::vector<uint32_t> k_list =
                    sorted_unique_u32(cfg.outlier_k_ladder);
            const uint64_t max_rows = kvoutlier::kKvOutlierMaxRows;
            if (rows_total <= max_rows && dim <= kvoutlier::kKvOutlierMaxWidth &&
                dim <= kvoutlier::kKvOutlierMaxChannelId + 1u) {
                for (uint32_t bs : bs_list) {
                    for (uint32_t k : k_list) {
                        kvoutlier::KvOutlierConfig oc;
                        oc.block_size = bs;
                        oc.outlier_k = k;
                        oc.select_mode = kvoutlier::KvOutlierSelectMode::Channel;
                        oc.outlier_precision = kvoutlier::KvOutlierPrecision::F16;
                        oc.base_bits = 4;
                        oc.min_bits = 2;
                        oc.max_bits = 8;
                        oc.rotate = true;
                        oc.adaptive_bits = true;
                        oc.target_rel_error = cfg.max_rel_error;
                        oc.exact_fallback = true;
                        if (!kvoutlier::kv_outlier_config_valid(
                                    oc, static_cast<uint32_t>(dim))) {
                            continue;
                        }
                        std::vector<uint8_t> inner;
                        kvoutlier::KvOutlierStats ost;
                        const auto st = kvoutlier::kv_outlier_encode_block(
                                blocks, static_cast<size_t>(rows_total),
                                dim, oc, inner, &ost);
                        if (st != kvoutlier::KvOutlierStatus::Ok ||
                            inner.empty()) {
                            continue;
                        }
                        PlanSpec p;
                        p.top = StackTopCodec::Outlier;
                        p.mid = StackMidStage::Outlier;
                        p.back = StackBackStage::OutlierSplit;
                        p.outlier_split = true;
                        p.bits = ost.bits_max;
                        p.block_size = bs;
                        p.mid_stage_bytes = inner.size();
                        p.plan = "outlier_k" + std::to_string(k) +
                                 "_bs" + std::to_string(bs);
                        p.payload = std::move(inner);
                        evaluate_standalone(p, true);
                    }
                }
            }
        }

        // ---- Head-sharing standalone (multi-head) -------------------------
        if (cfg.enable_head_share && heads > 1u) {
            const uint32_t min_dim =
                    std::min<uint32_t>(tokens, dim);
            const std::vector<uint32_t> ranks =
                    sorted_unique_u32(cfg.rank_ladder);
            for (uint32_t r : ranks) {
                if (r > min_dim || r > cfg.max_rank ||
                    r > kvshare::kKvShareMaxRank) {
                    continue;
                }
                kvshare::KvHeadSharingConfig sc;
                sc.rank = r;
                sc.max_rank = r;
                sc.num_clusters = 0;
                sc.cluster_similarity_threshold = 0.55;
                sc.max_cluster_rel_error = 1.0;
                sc.max_head_rel_error = 1.0;
                sc.lossless_fallback = true;
                if (!kvshare::kv_share_config_valid(sc)) continue;
                std::vector<uint8_t> inner;
                kvshare::KvShareStats sst;
                const int32_t rc = kvshare::kv_share_compress(
                        blocks, heads, tokens, dim, sc, inner, &sst);
                if (rc != static_cast<int32_t>(kvshare::KvShareStatus::Ok) ||
                    inner.empty()) {
                    continue;
                }
                PlanSpec p;
                p.top = StackTopCodec::HeadShare;
                p.front = StackFrontStage::HeadShare;
                p.head_shared = true;
                p.rank = r;
                p.front_stage_bytes = inner.size();
                p.plan = "headshare_r" + std::to_string(r);
                p.payload = std::move(inner);
                evaluate_standalone(p, true);
            }
        }

        // ---- KvenQuant standalone (no SVD front) --------------------------
        if (cfg.enable_kven_quant) {
            const std::vector<uint8_t> bits_list = sorted_unique_u8(cfg.bits_ladder);
            const std::vector<uint32_t> bs_list = sorted_unique_u32(cfg.block_sizes);
            const std::vector<uint32_t> kbs_list =
                    sorted_unique_u32(cfg.entropy_block_sizes);
            for (uint32_t bs : bs_list) {
                for (uint32_t kbs : kbs_list) {
                    for (uint8_t bits : bits_list) {
                        if (bits != 4u && bits != 8u) continue;
                        std::vector<uint8_t> payload;
                        uint64_t quant_meta = 0, kven_bytes = 0;
                        if (!encode_kven_quant_payload(
                                    blocks, static_cast<size_t>(elements), bs,
                                    bits, kbs, payload, quant_meta, kven_bytes)) {
                            continue;
                        }
                        PlanSpec p;
                        p.top = StackTopCodec::KvenQuant;
                        p.mid = StackMidStage::KvenQuant;
                        p.back = StackBackStage::KvenEntropy;
                        p.bits = bits;
                        p.block_size = bs;
                        p.residual_tag = static_cast<uint32_t>(StackResidualTag::KvenQuant);
                        p.residual_present = true;
                        p.entropy_stage_used = true;
                        p.mid_stage_bytes = quant_meta;
                        p.entropy_stage_bytes = kven_bytes;
                        p.plan = "kvenquant_b" +
                                 std::to_string(static_cast<unsigned>(bits)) +
                                 "_bs" + std::to_string(bs) +
                                 "_kb" + std::to_string(kbs);
                        p.payload = std::move(payload);
                        ss.evaluate(p);
                    }
                }
            }
        }

        // ---- Split: KVSH low-rank front + residual codec ------------------
        if (cfg.enable_split && !cfg.rank_ladder.empty()) {
            const uint32_t min_dim = std::min<uint32_t>(tokens, dim);
            const std::vector<uint32_t> ranks =
                    sorted_unique_u32(cfg.rank_ladder);
            const bool head_share_front = heads > 1u;
            const std::vector<uint32_t> bs_list =
                    sorted_unique_u32(cfg.block_sizes);
            const std::vector<uint32_t> k_list =
                    sorted_unique_u32(cfg.outlier_k_ladder);
            const std::vector<uint32_t> kbs_list =
                    sorted_unique_u32(cfg.entropy_block_sizes);
            const std::vector<uint8_t> bits_list =
                    sorted_unique_u8(cfg.bits_ladder);
            for (uint32_t r : ranks) {
                if (r > min_dim || r > cfg.max_rank ||
                    r > kvshare::kKvShareMaxRank) {
                    continue;
                }
                kvshare::KvHeadSharingConfig sc;
                sc.rank = r;
                sc.max_rank = r;
                sc.num_clusters = (heads == 1u) ? 1u : 0u;
                sc.cluster_similarity_threshold = 0.55;
                sc.max_cluster_rel_error = 1.0;
                sc.max_head_rel_error = 1.0;
                sc.lossless_fallback = false;
                if (!kvshare::kv_share_config_valid(sc)) continue;
                std::vector<uint8_t> lowrank_raw;
                kvshare::KvShareStats sst;
                const int32_t rc = kvshare::kv_share_compress(
                        blocks, heads, tokens, dim, sc, lowrank_raw, &sst);
                if (rc != static_cast<int32_t>(kvshare::KvShareStatus::Ok) ||
                    lowrank_raw.empty()) {
                    continue;
                }
                uint32_t lh = 0, lt = 0, ld = 0;
                std::vector<float> lowrank_vals;
                const int32_t drc = kvshare::kv_share_decompress(
                        lowrank_raw.data(), lowrank_raw.size(), lowrank_vals,
                        &lh, &lt, &ld, nullptr);
                if (drc != static_cast<int32_t>(kvshare::KvShareStatus::Ok) ||
                    lh != heads || lt != tokens || ld != dim ||
                    lowrank_vals.size() != elements) {
                    continue;
                }
                if (!all_finite(lowrank_vals)) continue;
                const Metrics fm =
                        measure_metrics(blocks, lowrank_vals.data(),
                                        static_cast<size_t>(elements));
                std::vector<float> residual(static_cast<size_t>(elements));
                for (uint64_t i = 0; i < elements; ++i) {
                    const float d = blocks[i] - lowrank_vals[i];
                    if (!std::isfinite(d)) {
                        residual.clear();
                        break;
                    }
                    residual[i] = d;
                }
                if (residual.empty()) continue;

                std::vector<uint8_t> lowrank_stored = lowrank_raw;
                bool lw_wrapped = false;
                if (cfg.enable_wire_entropy && !lowrank_raw.empty()) {
                    std::vector<uint8_t> wrapped;
                    if (kven_wrap_bytes(lowrank_raw, wrapped) &&
                        wrapped.size() < lowrank_stored.size()) {
                        lowrank_stored = std::move(wrapped);
                        lw_wrapped = true;
                    }
                }

                auto make_split_plan = [&](StackResidualTag tag, uint8_t bits,
                                           uint32_t bs, const std::string & tail,
                                           const std::vector<uint8_t> & respayload,
                                           uint64_t mid_bytes,
                                           uint64_t entropy_bytes,
                                           bool entropy_used,
                                           bool residual_present) {
                    PlanSpec p;
                    p.top = StackTopCodec::Split;
                    p.front = head_share_front ? StackFrontStage::HeadShare
                                               : StackFrontStage::Svd;
                    p.head_shared = head_share_front;
                    p.mid = StackMidStage::None;
                    p.back = StackBackStage::None;
                    if (tag == StackResidualTag::KvenQuant) {
                        p.mid = StackMidStage::KvenQuant;
                        p.back = StackBackStage::KvenEntropy;
                    } else if (tag == StackResidualTag::Kvql) {
                        p.mid = StackMidStage::Kvql;
                    } else if (tag == StackResidualTag::Kvec) {
                        p.mid = StackMidStage::Kvec;
                    } else if (tag == StackResidualTag::Outlier) {
                        p.mid = StackMidStage::Outlier;
                    }
                    if (tag != StackResidualTag::KvenQuant && lw_wrapped) {
                        p.back = StackBackStage::WireEntropy;
                    }
                    p.rank = r;
                    p.bits = bits;
                    p.block_size = bs;
                    p.residual_tag = static_cast<uint32_t>(tag);
                    p.residual_present = residual_present;
                    p.entropy_stage_used = entropy_used;
                    p.container_bytes = 16;
                    p.front_stage_bytes = lowrank_stored.size();
                    p.mid_stage_bytes = mid_bytes;
                    p.entropy_stage_bytes = entropy_bytes;
                    p.front_stage_rel_error = fm.rel_frobenius;
                    p.plan = std::string("split_") +
                             (head_share_front ? "headshare" : "svd") +
                             "_r" + std::to_string(r) + tail;
                    p.payload = build_split_payload(
                            head_share_front, lw_wrapped, tag, false,
                            lowrank_stored, respayload);
                    ss.evaluate(p);
                };

                // Zero residual candidate (pure low-rank).
                make_split_plan(StackResidualTag::Zero, 0, 0, "_zero",
                                std::vector<uint8_t>{}, 0, 0,
                                lw_wrapped, false);

                // KvenQuant residual candidates.
                if (cfg.enable_kven_quant) {
                    for (uint32_t bs : bs_list) {
                        for (uint32_t kbs : kbs_list) {
                            for (uint8_t bits : bits_list) {
                                if (bits != 4u && bits != 8u) continue;
                                std::vector<uint8_t> rp;
                                uint64_t qmeta = 0, kbytes = 0;
                                if (!encode_kven_quant_payload(
                                            residual.data(),
                                            static_cast<size_t>(elements), bs, bits,
                                            kbs, rp, qmeta, kbytes)) {
                                    continue;
                                }
                                std::string tail = "_kvenq_b" +
                                        std::to_string(static_cast<unsigned>(bits)) +
                                        "_bs" + std::to_string(bs) +
                                        "_kb" + std::to_string(kbs) +
                                        "_lw" + std::to_string(lw_wrapped ? 1 : 0);
                                make_split_plan(StackResidualTag::KvenQuant, bits, bs,
                                                tail, rp, qmeta, kbytes, true, true);
                            }
                        }
                    }
                }

                // KVQL residual candidates.
                if (cfg.enable_kvql) {
                    for (uint32_t bs : bs_list) {
                        if (!is_power_of_two(bs)) continue;
                        for (uint8_t bits : bits_list) {
                            if (bits < 2u || bits > 16u) continue;
                            kvquant::KvQuantConfig qc;
                            qc.block_size = bs;
                            qc.bits = bits;
                            qc.mode = kvquant::KvQuantMode::Symmetric;
                            qc.rotate = true;
                            qc.lossless_raw = false;
                            if (!kvquant::kv_quant_config_valid(qc)) continue;
                            std::vector<uint8_t> rp;
                            kvquant::KvQuantStats qst;
                            const auto st = kvquant::kv_quant_encode(
                                    residual.data(), residual.size(), qc, rp, &qst);
                            if (st != kvquant::KvQuantStatus::Ok || rp.empty()) continue;
                            std::string tail = "_kvql_b" +
                                    std::to_string(static_cast<unsigned>(bits)) +
                                    "_bs" + std::to_string(bs) +
                                    "_lw" + std::to_string(lw_wrapped ? 1 : 0);
                            make_split_plan(StackResidualTag::Kvql, bits, bs, tail,
                                            rp, rp.size(), 0,
                                            lw_wrapped, true);
                        }
                    }
                }

                // KVEC residual candidates.
                if (cfg.enable_kvec) {
                    for (uint32_t bs : bs_list) {
                        for (uint8_t bits : bits_list) {
                            if (bits < 2u || bits > 16u) continue;
                            kvec::KvEcConfig ec;
                            ec.block_size = bs;
                            ec.bits = bits;
                            ec.gain = 1.0f;
                            ec.decay = 1.0f;
                            ec.dither = false;
                            ec.lossless_raw = false;
                            ec.auto_fallback = true;
                            ec.integer_fast_path = true;
                            if (!kvec::kv_ec_config_valid(ec)) continue;
                            std::vector<uint8_t> rp;
                            kvec::KvEcStats est;
                            const auto st = kvec::kv_ec_encode(
                                    residual.data(), residual.size(), ec, rp, &est);
                            if (st != kvec::KvEcStatus::Ok || rp.empty()) continue;
                            std::string tail = "_kvec_b" +
                                    std::to_string(static_cast<unsigned>(bits)) +
                                    "_bs" + std::to_string(bs) +
                                    "_lw" + std::to_string(lw_wrapped ? 1 : 0);
                            make_split_plan(StackResidualTag::Kvec, bits, bs, tail,
                                            rp, rp.size(), 0,
                                            lw_wrapped, true);
                        }
                    }
                }

                // KVOC outlier residual candidates.
                if (cfg.enable_outlier &&
                    rows_total <= kvoutlier::kKvOutlierMaxRows &&
                    dim <= kvoutlier::kKvOutlierMaxWidth &&
                    dim <= kvoutlier::kKvOutlierMaxChannelId + 1u) {
                    for (uint32_t bs : bs_list) {
                        for (uint32_t k : k_list) {
                            kvoutlier::KvOutlierConfig oc;
                            oc.block_size = bs;
                            oc.outlier_k = k;
                            oc.select_mode = kvoutlier::KvOutlierSelectMode::Channel;
                            oc.outlier_precision = kvoutlier::KvOutlierPrecision::F16;
                            oc.base_bits = 4;
                            oc.min_bits = 2;
                            oc.max_bits = 8;
                            oc.rotate = true;
                            oc.adaptive_bits = true;
                            oc.target_rel_error = cfg.max_rel_error;
                            oc.exact_fallback = true;
                            if (!kvoutlier::kv_outlier_config_valid(
                                        oc, static_cast<uint32_t>(dim))) {
                                continue;
                            }
                            std::vector<uint8_t> rp;
                            kvoutlier::KvOutlierStats ost;
                            const auto st = kvoutlier::kv_outlier_encode_block(
                                    residual.data(),
                                    static_cast<size_t>(rows_total),
                                    dim, oc, rp, &ost);
                            if (st != kvoutlier::KvOutlierStatus::Ok ||
                                rp.empty()) {
                                continue;
                            }
                            std::string tail = "_outlier_k" +
                                    std::to_string(k) + "_bs" +
                                    std::to_string(bs) +
                                    "_lw" + std::to_string(lw_wrapped ? 1 : 0);
                            make_split_plan(StackResidualTag::Outlier, 0, bs,
                                            tail, rp, rp.size(), 0,
                                            lw_wrapped, true);
                        }
                    }
                }
            }
        }
    }

    // ---- Selection results -------------------------------------------------
    if (!ss.have_best) {
        out.clear();
        StackStatus status = StackStatus::ErrorBudgetUnsatisfiable;
        if (!ss.any_decode_ok) {
            status = (stats->candidates_evaluated == 0)
                    ? StackStatus::ErrorBudgetUnsatisfiable
                    : StackStatus::EncodeFailed;
        } else if (!ss.any_error_ok) {
            status = StackStatus::ErrorBudgetUnsatisfiable;
        } else if (!ss.any_byte_ok) {
            status = StackStatus::ByteBudgetUnsatisfiable;
        } else if (!ss.any_ratio_ok) {
            status = StackStatus::TargetRatioUnsatisfiable;
        }
        if (stats->receipt_canonical.empty()) {
            stats->receipt_canonical = "kvstack-receipt/v1;valid=0;reason=" +
                                       std::string(stack_status_reason(status));
        }
        return status;
    }

    out = ss.best_wire;
    stats->wire_bytes = out.size();
    stats->metadata_bytes = make_metadata(ss.best_plan).size();
    stats->envelope_bytes = kStackHeaderBytes + stats->metadata_bytes;
    stats->container_bytes = ss.best_plan.container_bytes;
    stats->payload_bytes = out.size() - stats->envelope_bytes;
    stats->front_stage_bytes = ss.best_plan.front_stage_bytes;
    stats->mid_stage_bytes = ss.best_plan.mid_stage_bytes;
    stats->entropy_stage_bytes = ss.best_plan.entropy_stage_bytes;
    stats->compression_ratio =
            static_cast<double>(raw_bytes) / static_cast<double>(out.size());
    stats->memory_ratio =
            static_cast<double>(out.size()) / static_cast<double>(raw_bytes);
    stats->rel_frobenius_error = ss.best_metrics.rel_frobenius;
    stats->mae = ss.best_metrics.mae;
    stats->max_abs_error = ss.best_metrics.max_abs;
    stats->front_stage_rel_error = ss.best_plan.front_stage_rel_error;
    stats->mid_stage_rel_error = ss.best_metrics.rel_frobenius;
    stats->entropy_stage_rel_error = 0.0;
    stats->error_measured = true;
    stats->lossless = (ss.best_metrics.max_abs == 0.0 &&
                       ss.best_metrics.rel_frobenius == 0.0) ||
                      ss.best_plan.top == StackTopCodec::Raw;
    stats->fallback_used = ss.best_plan.fallback_used;
    stats->fallback_reason = ss.best_plan.fallback_used
            ? (ss.any_compressed_feasible ? "compressed-not-smaller"
               : ss.best_plan.fallback_reason)
            : "none";
    stats->wire_entropy_wrapped = ss.best_plan.wire_entropy;
    stats->residual_present = ss.best_plan.residual_present;
    stats->head_shared = ss.best_plan.head_shared;
    stats->outlier_split = ss.best_plan.outlier_split;
    stats->entropy_stage_used = ss.best_plan.entropy_stage_used;
    stats->top_codec = ss.best_plan.top;
    stats->front_stage = ss.best_plan.front;
    stats->mid_stage = ss.best_plan.mid;
    stats->back_stage = ss.best_plan.back;
    stats->rank = ss.best_plan.rank;
    stats->bits = ss.best_plan.bits;
    stats->block_size = ss.best_plan.block_size;
    stats->residual_tag = ss.best_plan.residual_tag;
    stats->plan = ss.best_plan.plan;
    stats->plan_digest = stack_fnv1a64(
            reinterpret_cast<const uint8_t *>(make_metadata(ss.best_plan).data()),
            make_metadata(ss.best_plan).size());
    stats->receipt_sha256 = stack_sha256_hex(out.data(), out.size());
    stats->receipt_canonical = "kvstack-receipt/v1;valid=1;plan=" + stats->plan +
            ";top=" + stack_top_codec_name(stats->top_codec) +
            ";heads=" + std::to_string(heads) +
            ";tokens=" + std::to_string(tokens) +
            ";dim=" + std::to_string(dim) +
            ";raw=" + std::to_string(raw_bytes) +
            ";wire=" + std::to_string(out.size()) +
            ";envelope=" + std::to_string(stats->envelope_bytes) +
            ";front=" + std::to_string(stats->front_stage_bytes) +
            ";mid=" + std::to_string(stats->mid_stage_bytes) +
            ";entropy=" + std::to_string(stats->entropy_stage_bytes) +
            ";rel=" + std::to_string(stats->rel_frobenius_error) +
            ";fallback=" + stats->fallback_reason +
            ";config=" + std::to_string(stack_config_digest(cfg)) +
            ";sha256=" + stats->receipt_sha256;
    return StackStatus::Ok;
}

StackStatus compress_common(const float * blocks, uint32_t heads,
                            uint32_t tokens, uint32_t dim,
                            const StackConfig & cfg,
                            std::vector<uint8_t> & out, StackStats * stats) {
    out.clear();
    StackStats local;
    StackStats * st = stats ? stats : &local;
    *st = StackStats{};
    if (blocks == nullptr) return StackStatus::InvalidArgument;
    if (heads == 0 || tokens == 0 || dim == 0) return StackStatus::EmptyInput;
    if (heads > kStackMaxHeads || tokens > kStackMaxTokens ||
        dim > kStackMaxDim) {
        return StackStatus::OverflowLimit;
    }
    const uint64_t elements = static_cast<uint64_t>(heads) * tokens * dim;
    if (elements > kStackMaxElements || elements == 0) {
        return StackStatus::OverflowLimit;
    }
    std::string cfg_reason;
    if (!stack_config_valid(cfg, &cfg_reason)) {
        if (stats) stats->receipt_canonical =
                "kvstack-receipt/v1;valid=0;reason=" + cfg_reason;
        return StackStatus::InvalidConfig;
    }
    for (uint64_t i = 0; i < elements; ++i) {
        if (!std::isfinite(blocks[i])) return StackStatus::NonFiniteInput;
    }
    return run_search(blocks, heads, tokens, dim, cfg, out, st);
}

} // namespace

StackStatus kv_stack_compress(const float * block, uint32_t tokens, uint32_t dim,
                              const StackConfig & cfg,
                              std::vector<uint8_t> & out,
                              StackStats * stats) {
    return compress_common(block, 1u, tokens, dim, cfg, out, stats);
}

StackStatus kv_stack_compress_heads(const float * blocks, uint32_t heads,
                                    uint32_t tokens, uint32_t dim,
                                    const StackConfig & cfg,
                                    std::vector<uint8_t> & out,
                                    StackStats * stats) {
    return compress_common(blocks, heads, tokens, dim, cfg, out, stats);
}

StackStatus kv_stack_decompress_heads(const uint8_t * wire, size_t wire_len,
                                      std::vector<float> & out,
                                      uint32_t * out_heads, uint32_t * out_tokens,
                                      uint32_t * out_dim, StackStats * stats) {
    out.clear();
    StackStats local;
    StackStats * st = stats ? stats : &local;
    *st = StackStats{};
    if (wire == nullptr) return StackStatus::InvalidArgument;
    if (wire_len < kStackHeaderBytes) return StackStatus::TruncatedWire;
    DecodedInfo info;
    const uint32_t heads = load_u32(wire + 8);
    const uint32_t tokens = load_u32(wire + 12);
    const uint32_t dim = load_u32(wire + 16);
    const StackStatus status = decode_wire(wire, wire_len, out,
                                           out_heads, out_tokens, out_dim,
                                           &info);
    if (status != StackStatus::Ok) {
        out.clear();
        return status;
    }
    std::vector<uint8_t> wire_copy(wire, wire + wire_len);
    fill_decode_stats(nullptr, *st, info, heads, tokens, dim, wire_len, wire_copy);
    return StackStatus::Ok;
}

StackStatus kv_stack_decompress(const uint8_t * wire, size_t wire_len,
                                std::vector<float> & out,
                                uint32_t * out_tokens, uint32_t * out_dim,
                                StackStats * stats) {
    out.clear();
    StackStats local;
    StackStats * st = stats ? stats : &local;
    *st = StackStats{};
    if (wire == nullptr) return StackStatus::InvalidArgument;
    if (wire_len < kStackHeaderBytes) return StackStatus::TruncatedWire;
    uint32_t h = 0, t = 0, d = 0;
    DecodedInfo info;
    const StackStatus status = decode_wire(wire, wire_len, out,
                                           &h, &t, &d, &info);
    if (status != StackStatus::Ok) {
        out.clear();
        return status;
    }
    if (h != 1u) {
        out.clear();
        return StackStatus::DimensionMismatch;
    }
    if (out_tokens) *out_tokens = t;
    if (out_dim) *out_dim = d;
    std::vector<uint8_t> wire_copy(wire, wire + wire_len);
    fill_decode_stats(nullptr, *st, info, h, t, d, wire_len, wire_copy);
    return StackStatus::Ok;
}

// -----------------------------------------------------------------------------
// Receipt
// -----------------------------------------------------------------------------

StackReceipt stack_make_receipt(const uint8_t * wire, size_t wire_len) {
    StackReceipt r;
    r.status = StackStatus::InvalidArgument;
    r.reason = stack_status_reason(r.status);
    if (wire == nullptr) return r;
    DecodedInfo info;
    const StackStatus st = parse_header_checked(
            wire, wire_len, &info, nullptr, nullptr, nullptr, nullptr);
    r.status = st;
    r.reason = stack_status_reason(st);
    if (st != StackStatus::Ok) return r;
    r.valid = true;
    r.heads = load_u32(wire + 8);
    r.tokens = load_u32(wire + 12);
    r.dim = load_u32(wire + 16);
    r.raw_bytes = info.raw_bytes;
    r.payload_bytes = info.payload_bytes;
    r.wire_bytes = wire_len;
    r.metadata_bytes = info.metadata_bytes;
    r.checksum = load_u64(wire + 48);
    r.reported_rel_error = info.reported_rel_error;
    r.flags = info.flags;
    r.top_codec = info.top;
    r.front_stage = info.front;
    r.mid_stage = info.mid;
    r.back_stage = info.back;
    r.metadata = info.metadata;
    stack_sha256(wire, wire_len, r.digest);
    r.sha256_hex = stack_digest_hex(r.digest);
    return r;
}

std::string stack_receipt_canonical(const StackReceipt & receipt) {
    if (!receipt.valid) {
        return "kvstack-receipt/v1;valid=0;status=" + std::string(receipt.reason);
    }
    std::string s = "kvstack-receipt/v1;valid=1";
    s += ";top=" + std::string(stack_top_codec_name(receipt.top_codec));
    s += ";front=" + std::string(stack_front_stage_name(receipt.front_stage));
    s += ";mid=" + std::string(stack_mid_stage_name(receipt.mid_stage));
    s += ";back=" + std::string(stack_back_stage_name(receipt.back_stage));
    s += ";heads=" + std::to_string(receipt.heads);
    s += ";tokens=" + std::to_string(receipt.tokens);
    s += ";dim=" + std::to_string(receipt.dim);
    s += ";raw=" + std::to_string(receipt.raw_bytes);
    s += ";wire=" + std::to_string(receipt.wire_bytes);
    s += ";payload=" + std::to_string(receipt.payload_bytes);
    s += ";meta=" + std::to_string(receipt.metadata_bytes);
    s += ";checksum=" + std::to_string(receipt.checksum);
    s += ";flags=" + std::to_string(static_cast<unsigned>(receipt.flags));
    s += ";rel=" + std::to_string(receipt.reported_rel_error);
    s += ";sha256=" + receipt.sha256_hex;
    return s;
}

bool stack_verify_receipt(const StackReceipt & receipt) {
    if (!receipt.valid) return false;
    if (receipt.status != StackStatus::Ok) return false;
    if (receipt.reason != "OK") return false;
    if (receipt.wire_bytes == 0 || receipt.raw_bytes == 0) return false;
    if (receipt.sha256_hex.size() != 64) return false;
    if (stack_digest_hex(receipt.digest) != receipt.sha256_hex) return false;
    return true;
}

} // namespace kvstack
} // namespace cyber_llama
