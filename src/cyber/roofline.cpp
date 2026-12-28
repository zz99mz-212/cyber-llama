// SPDX-License-Identifier: MIT
// Provenance-Declaration: cyber-llama fork addition (commit 128a487c7, module roofline; rights MIT-llama-fork; base LICENSE MIT, NOTICE.cyber.md).
// Origin: standard-engineering (analytical roofline cost model (standard performance formula, no external citation)).
// Clean-room: authored for cyber-llama from published algorithms, standard mathematics, public specifications and concept-level design notes; no third-party or sibling-repository code copied (NOTICE.cyber.md section 2).
// Provenance note: author declaration observed on disk; not an independent legal attestation.
// Deterministic inference roofline / cost model (R251 prototype).
//
// Purely classical CPU arithmetic over synthetic descriptors:
//   - validated hardware/model/workload descriptors with typed NODATA/RED,
//   - deterministic operation counts (MAC/FLOPs) and bytes (weights, KV,
//     activations, I/O) for matvec/attention/FFN/prefill/decode/codec ops,
//   - roofline time = max(compute time, memory time) + launch overhead,
//   - arithmetic intensity, ridge point, bottleneck class, energy model,
//   - measured-vs-predicted calibration with matched naive controls,
//   - canonical receipts hashed with a self-contained FIPS 180-4 SHA-256.
//
// No hardware is measured, no model is run, and no quantum algorithm, device,
// speedup or physical-spacetime claim is made.

#include "cyber_llama/roofline.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <initializer_list>
#include <limits>

namespace cyber_llama {
namespace roofline {

namespace {

// -----------------------------------------------------------------------------
// Self-contained FIPS 180-4 SHA-256 (clean-room)
// -----------------------------------------------------------------------------

constexpr uint32_t kSha256K[64] = {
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

inline uint32_t rotr32(uint32_t value, uint32_t shift) noexcept {
    return (value >> shift) | (value << (32u - shift));
}

void sha256_compress(uint32_t state[8], const uint8_t block[64]) noexcept {
    uint32_t w[64];
    for (uint32_t i = 0; i < 16; ++i) {
        const uint32_t j = 4u * i;
        w[i] = (static_cast<uint32_t>(block[j]) << 24)
             | (static_cast<uint32_t>(block[j + 1]) << 16)
             | (static_cast<uint32_t>(block[j + 2]) << 8)
             | static_cast<uint32_t>(block[j + 3]);
    }
    for (uint32_t i = 16; i < 64; ++i) {
        const uint32_t s0 = rotr32(w[i - 15], 7) ^ rotr32(w[i - 15], 18) ^ (w[i - 15] >> 3);
        const uint32_t s1 = rotr32(w[i - 2], 17) ^ rotr32(w[i - 2], 19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }

    uint32_t a = state[0], b = state[1], c = state[2], d = state[3];
    uint32_t e = state[4], f = state[5], g = state[6], h = state[7];

    for (uint32_t i = 0; i < 64; ++i) {
        const uint32_t s1 = rotr32(e, 6) ^ rotr32(e, 11) ^ rotr32(e, 25);
        const uint32_t ch = (e & f) ^ ((~e) & g);
        const uint32_t t1 = h + s1 + ch + kSha256K[i] + w[i];
        const uint32_t s0 = rotr32(a, 2) ^ rotr32(a, 13) ^ rotr32(a, 22);
        const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        const uint32_t t2 = s0 + maj;
        h = g; g = f; f = e; e = d + t1;
        d = c; c = b; b = a; a = t1 + t2;
    }

    state[0] += a; state[1] += b; state[2] += c; state[3] += d;
    state[4] += e; state[5] += f; state[6] += g; state[7] += h;
}

void sha256_bytes(const uint8_t * data, size_t len, uint8_t out[32]) noexcept {
    uint32_t state[8] = {
        0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u,
    };

    const size_t full = len / 64u;
    for (size_t i = 0; i < full; ++i) {
        sha256_compress(state, data + i * 64u);
    }

    uint8_t tail[128] = {0};
    const size_t remainder = len % 64u;
    if (remainder != 0) {
        std::memcpy(tail, data + full * 64u, remainder);
    }
    tail[remainder] = 0x80u;
    const size_t tail_len = (remainder < 56u) ? 64u : 128u;
    const uint64_t bit_len = static_cast<uint64_t>(len) * 8ull;
    for (uint32_t i = 0; i < 8; ++i) {
        tail[tail_len - 1u - i] = static_cast<uint8_t>(bit_len >> (8u * i));
    }
    for (size_t off = 0; off < tail_len; off += 64u) {
        sha256_compress(state, tail + off);
    }

    for (uint32_t i = 0; i < 8; ++i) {
        out[4u * i]     = static_cast<uint8_t>(state[i] >> 24);
        out[4u * i + 1] = static_cast<uint8_t>(state[i] >> 16);
        out[4u * i + 2] = static_cast<uint8_t>(state[i] >> 8);
        out[4u * i + 3] = static_cast<uint8_t>(state[i]);
    }
}

std::string hex_digest(const uint8_t digest[32]) {
    static const char kHex[] = "0123456789abcdef";
    std::string out(64u, '0');
    for (size_t i = 0; i < 32u; ++i) {
        out[2u * i]     = kHex[digest[i] >> 4];
        out[2u * i + 1] = kHex[digest[i] & 0x0fu];
    }
    return out;
}

std::string sha256_hex(const std::string & bytes) {
    uint8_t digest[32];
    sha256_bytes(reinterpret_cast<const uint8_t *>(bytes.data()), bytes.size(), digest);
    return hex_digest(digest);
}

// -----------------------------------------------------------------------------
// Deterministic formatting helpers (receipts)
// -----------------------------------------------------------------------------

std::string fmt_u64(uint64_t value) {
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%llu", static_cast<unsigned long long>(value));
    return std::string(buf);
}

std::string fmt_u32(uint32_t value) {
    char buf[16];
    std::snprintf(buf, sizeof(buf), "%u", static_cast<unsigned>(value));
    return std::string(buf);
}

std::string fmt_double(double value) {
    char buf[48];
    std::snprintf(buf, sizeof(buf), "%.17g", value);
    return std::string(buf);
}

std::string fmt_bool(bool value) { return value ? "1" : "0"; }

// -----------------------------------------------------------------------------
// Checked integer arithmetic
// -----------------------------------------------------------------------------

bool mul_u64(uint64_t a, uint64_t b, uint64_t & out) noexcept {
    if (a != 0 && b > std::numeric_limits<uint64_t>::max() / a) {
        return false;
    }
    out = a * b;
    return true;
}

bool add_u64(uint64_t a, uint64_t b, uint64_t & out) noexcept {
    if (b > std::numeric_limits<uint64_t>::max() - a) {
        return false;
    }
    out = a + b;
    return true;
}

// Element count -> whole bytes. Block-quant dtypes have fractional bytes per
// element, so round up to a whole byte. Fails closed on non-finite overflow.
bool elems_to_bytes(uint64_t elems, double bytes_per_element, uint64_t & out) noexcept {
    if (!(bytes_per_element > 0.0) || !std::isfinite(bytes_per_element)) {
        return false;
    }
    const double raw = static_cast<double>(elems) * bytes_per_element;
    if (!std::isfinite(raw) || raw < 0.0 || raw > 1.8e19) {
        return false;
    }
    out = static_cast<uint64_t>(std::ceil(raw));
    return true;
}

// Accumulates one operation's counts with checked products and sums.
struct WorkAcc {
    bool overflow = false;
    uint64_t macs = 0;
    uint64_t weight_elems = 0;
    uint64_t kv_elems = 0;
    uint64_t activation_elems = 0;
    uint64_t io_bytes = 0;
    uint32_t launches = 0;

    void add(uint64_t & dst, std::initializer_list<uint64_t> factors) noexcept {
        uint64_t product = 1;
        for (const uint64_t factor : factors) {
            if (!mul_u64(product, factor, product)) {
                overflow = true;
                return;
            }
        }
        if (!add_u64(dst, product, dst)) {
            overflow = true;
        }
    }

    void add_launches(uint32_t count) noexcept {
        if (launches > std::numeric_limits<uint32_t>::max() - count) {
            overflow = true;
            return;
        }
        launches += count;
    }
};

// Per-block work formulas (documented in the header). `scale` is 1 for a
// single block and `layers` for a full-model pass.
void accumulate_attention(WorkAcc & acc, uint64_t scale, uint64_t d_model,
                          uint64_t kv_dim, uint64_t head_dim, uint64_t n_heads,
                          uint64_t tokens, uint64_t context, uint64_t batch) noexcept {
    // Projections: Q (d x d), K/V (d x kv), O (d x d).
    acc.add(acc.macs, {scale, tokens, 2u, d_model, d_model});
    acc.add(acc.macs, {scale, tokens, 2u, d_model, kv_dim});
    // Scores + weighted values: 2 * t * ctx * head_dim * heads MACs.
    acc.add(acc.macs, {scale, tokens, 2u, context, head_dim, n_heads});
    acc.add(acc.weight_elems, {scale, 2u, d_model, d_model});
    acc.add(acc.weight_elems, {scale, 2u, d_model, kv_dim});
    // K and V are read once per sequence over the attended context.
    acc.add(acc.kv_elems, {scale, 2u, batch, context, kv_dim});
    acc.add(acc.activation_elems, {scale, 2u, tokens, d_model});
}

void accumulate_ffn(WorkAcc & acc, uint64_t scale, uint64_t d_model,
                    uint64_t d_ff, uint64_t tokens) noexcept {
    // Up/gate + down: 2 matrices, 2 * t * d * d_ff MACs.
    acc.add(acc.macs, {scale, 2u, tokens, d_model, d_ff});
    acc.add(acc.weight_elems, {scale, 2u, d_model, d_ff});
    acc.add(acc.activation_elems, {scale, tokens, d_model});
    acc.add(acc.activation_elems, {scale, tokens, d_ff});
}

struct Dims {
    uint64_t layers = 0;
    uint64_t d_model = 0;
    uint64_t d_ff = 0;
    uint64_t n_heads = 0;
    uint64_t n_kv_heads = 0;
    uint64_t head_dim = 0;
    uint64_t kv_dim = 0;
};

} // namespace

// -----------------------------------------------------------------------------
// Names and reasons
// -----------------------------------------------------------------------------

const char * roofline_code_name(RooflineCode code) noexcept {
    switch (code) {
        case RooflineCode::Ok: return "ok";
        case RooflineCode::InvalidArgument: return "invalid-argument";
        case RooflineCode::MissingHardware: return "missing-hardware";
        case RooflineCode::MissingModel: return "missing-model";
        case RooflineCode::UnknownHardware: return "unknown-hardware";
        case RooflineCode::InvalidHardware: return "invalid-hardware";
        case RooflineCode::InvalidShape: return "invalid-shape";
        case RooflineCode::InvalidDtype: return "invalid-dtype";
        case RooflineCode::NonFinite: return "non-finite";
        case RooflineCode::NoData: return "no-data";
        case RooflineCode::Overflow: return "overflow";
        case RooflineCode::InsufficientMemory: return "insufficient-memory";
        case RooflineCode::ComputeLimit: return "compute-limit";
        case RooflineCode::TamperedReceipt: return "tampered-receipt";
    }
    return "unknown-code";
}

const char * roofline_code_reason(RooflineCode code) noexcept {
    switch (code) {
        case RooflineCode::Ok: return "OK";
        case RooflineCode::InvalidArgument: return "NODATA:invalid-argument";
        case RooflineCode::MissingHardware: return "NODATA:missing-hardware";
        case RooflineCode::MissingModel: return "NODATA:missing-model";
        case RooflineCode::UnknownHardware: return "NODATA:unknown-hardware";
        case RooflineCode::InvalidHardware: return "NODATA:invalid-hardware";
        case RooflineCode::InvalidShape: return "NODATA:invalid-shape";
        case RooflineCode::InvalidDtype: return "NODATA:invalid-dtype";
        case RooflineCode::NonFinite: return "NODATA:non-finite";
        case RooflineCode::NoData: return "NODATA:no-data";
        case RooflineCode::Overflow: return "NODATA:overflow";
        case RooflineCode::InsufficientMemory: return "RED:insufficient-memory";
        case RooflineCode::ComputeLimit: return "RED:compute-limit";
        case RooflineCode::TamperedReceipt: return "NODATA:tampered-receipt";
    }
    return "NODATA:unknown-code";
}

bool roofline_code_is_red(RooflineCode code) noexcept {
    return code == RooflineCode::InsufficientMemory || code == RooflineCode::ComputeLimit;
}

// -----------------------------------------------------------------------------
// Dtype, op, bottleneck, hardware-kind names
// -----------------------------------------------------------------------------

RooflineDtypeSpec roofline_dtype_spec(RooflineDtype dtype) noexcept {
    switch (dtype) {
        case RooflineDtype::F32:  return {"f32", 4.0, 32.0, false, true};
        case RooflineDtype::F16:  return {"f16", 2.0, 16.0, false, true};
        case RooflineDtype::BF16: return {"bf16", 2.0, 16.0, false, true};
        // ggml block sizes: payload bytes per block / elements per block.
        case RooflineDtype::Q8_0: return {"q8_0", 34.0 / 32.0, 8.5, true, true};
        case RooflineDtype::Q6_K: return {"q6_k", 210.0 / 256.0, 6.5625, true, true};
        case RooflineDtype::Q5_K: return {"q5_k", 176.0 / 256.0, 5.5, true, true};
        case RooflineDtype::Q4_K: return {"q4_k", 144.0 / 256.0, 4.5, true, true};
        case RooflineDtype::Q4_0: return {"q4_0", 18.0 / 32.0, 4.5, true, true};
        case RooflineDtype::Q2_K: return {"q2_k", 84.0 / 256.0, 2.625, true, true};
        case RooflineDtype::I8:   return {"i8", 1.0, 8.0, false, true};
        case RooflineDtype::Unknown: break;
    }
    return {};
}

const char * roofline_hardware_kind_name(RooflineHardwareKind kind) noexcept {
    switch (kind) {
        case RooflineHardwareKind::Cpu: return "cpu";
        case RooflineHardwareKind::Gpu: return "gpu";
        case RooflineHardwareKind::Npu: return "npu";
        case RooflineHardwareKind::Unknown: return "unknown";
    }
    return "unknown";
}

const char * roofline_op_name(RooflineOp op) noexcept {
    switch (op) {
        case RooflineOp::MatVec: return "matvec";
        case RooflineOp::Attention: return "attention";
        case RooflineOp::Ffn: return "ffn";
        case RooflineOp::Prefill: return "prefill";
        case RooflineOp::Decode: return "decode";
        case RooflineOp::Compression: return "compression";
        case RooflineOp::Decompression: return "decompression";
    }
    return "unknown-op";
}

const char * roofline_bottleneck_name(RooflineBottleneck bottleneck) noexcept {
    switch (bottleneck) {
        case RooflineBottleneck::Unknown: return "unknown";
        case RooflineBottleneck::Compute: return "compute";
        case RooflineBottleneck::Memory: return "memory";
        case RooflineBottleneck::Launch: return "launch";
        case RooflineBottleneck::Balanced: return "balanced";
    }
    return "unknown";
}

const char * roofline_execution_class() noexcept {
    return "classical-cpu-deterministic-roofline-model";
}

// -----------------------------------------------------------------------------
// Reference descriptors (synthetic, not measurements)
// -----------------------------------------------------------------------------

RooflineHardware roofline_reference_cpu() {
    RooflineHardware hw;
    hw.name = "synthetic-reference-cpu";
    hw.kind = RooflineHardwareKind::Cpu;
    hw.present = true;
    hw.compute_tflops = 0.5;
    hw.bandwidth_gbps = 50.0;
    hw.kernel_efficiency = 0.75;
    hw.launch_overhead_us = 2.0;
    hw.memory_bytes = 32ull * 1024ull * 1024ull * 1024ull;
    return hw;
}

RooflineHardware roofline_reference_gpu() {
    RooflineHardware hw;
    hw.name = "synthetic-reference-gpu";
    hw.kind = RooflineHardwareKind::Gpu;
    hw.present = true;
    hw.compute_tflops = 10.0;
    hw.bandwidth_gbps = 224.0;
    hw.kernel_efficiency = 0.6;
    hw.launch_overhead_us = 5.0;
    hw.memory_bytes = 8ull * 1024ull * 1024ull * 1024ull;
    return hw;
}

RooflineModel roofline_reference_model() {
    RooflineModel model;
    model.name = "synthetic-reference-model";
    model.present = true;
    model.layers = 32;
    model.d_model = 4096;
    model.d_ff = 11008;
    model.n_heads = 32;
    model.n_kv_heads = 8;
    model.head_dim = 128;
    model.weight_dtype = RooflineDtype::Q4_0;
    model.activation_dtype = RooflineDtype::F16;
    model.kv_dtype = RooflineDtype::F16;
    return model;
}

// -----------------------------------------------------------------------------
// Work derivation
// -----------------------------------------------------------------------------

RooflineWork roofline_derive_work(const RooflineModel & model,
                                 const RooflineWorkload & workload) noexcept {
    RooflineWork result;

    if (!model.present) {
        result.code = RooflineCode::MissingModel;
        return result;
    }

    const RooflineDtypeSpec weight_spec = roofline_dtype_spec(model.weight_dtype);
    const RooflineDtypeSpec activation_spec = roofline_dtype_spec(model.activation_dtype);
    const RooflineDtypeSpec kv_spec = roofline_dtype_spec(model.kv_dtype);
    if (!weight_spec.known || !activation_spec.known || !kv_spec.known) {
        result.code = RooflineCode::InvalidDtype;
        return result;
    }

    const bool codec_op = workload.op == RooflineOp::Compression ||
                          workload.op == RooflineOp::Decompression;

    WorkAcc acc;

    if (codec_op) {
        if (!std::isfinite(workload.compression_ratio)) {
            result.code = RooflineCode::NonFinite;
            return result;
        }
        if (!(workload.compression_ratio >= 1.0)) {
            result.code = RooflineCode::InvalidShape;
            return result;
        }
        if (workload.io_bytes == 0) {
            result.code = RooflineCode::InvalidShape;
            return result;
        }
        const double expanded = static_cast<double>(workload.io_bytes) / workload.compression_ratio;
        if (!std::isfinite(expanded) || expanded < 0.0 || expanded > 1.8e19) {
            result.code = RooflineCode::Overflow;
            return result;
        }
        const uint64_t other_side = static_cast<uint64_t>(std::floor(expanded + 0.5));
        acc.add(acc.io_bytes, {workload.io_bytes});
        acc.add(acc.io_bytes, {other_side});
        acc.macs = workload.io_bytes / kRooflineCodecBytesPerMac;
        acc.launches = 1;
    } else {
        if (workload.batch == 0 || workload.tokens == 0) {
            result.code = RooflineCode::InvalidShape;
            return result;
        }
        if (model.layers == 0 || model.d_model == 0 || model.head_dim == 0 ||
            model.n_heads == 0 || model.n_kv_heads == 0 ||
            model.n_kv_heads > model.n_heads ||
            model.n_heads % model.n_kv_heads != 0) {
            result.code = RooflineCode::InvalidShape;
            return result;
        }
        const bool uses_ffn = workload.op == RooflineOp::Ffn ||
                              workload.op == RooflineOp::Prefill ||
                              workload.op == RooflineOp::Decode;
        if (uses_ffn && model.d_ff == 0) {
            result.code = RooflineCode::InvalidShape;
            return result;
        }

        Dims dims;
        dims.layers = model.layers;
        dims.d_model = model.d_model;
        dims.d_ff = model.d_ff;
        dims.n_heads = model.n_heads;
        dims.n_kv_heads = model.n_kv_heads;
        dims.head_dim = model.head_dim;
        if (!mul_u64(dims.n_kv_heads, dims.head_dim, dims.kv_dim)) {
            result.code = RooflineCode::Overflow;
            return result;
        }

        const uint64_t tokens = workload.tokens;
        const uint64_t context = workload.context_tokens != 0
                                     ? workload.context_tokens
                                     : workload.tokens;

        switch (workload.op) {
            case RooflineOp::MatVec:
                acc.add(acc.macs, {tokens, dims.d_model, dims.d_model});
                acc.add(acc.weight_elems, {dims.d_model, dims.d_model});
                acc.add(acc.activation_elems, {2u, tokens, dims.d_model});
                acc.launches = 1;
                break;
            case RooflineOp::Attention:
                accumulate_attention(acc, 1u, dims.d_model, dims.kv_dim, dims.head_dim,
                                     dims.n_heads, tokens, context, workload.batch);
                acc.launches = 1;
                break;
            case RooflineOp::Ffn:
                accumulate_ffn(acc, 1u, dims.d_model, dims.d_ff, tokens);
                acc.launches = 1;
                break;
            case RooflineOp::Prefill:
            case RooflineOp::Decode: {
                accumulate_attention(acc, dims.layers, dims.d_model, dims.kv_dim,
                                     dims.head_dim, dims.n_heads, tokens, context,
                                     workload.batch);
                accumulate_ffn(acc, dims.layers, dims.d_model, dims.d_ff, tokens);
                const uint32_t layer_launches = static_cast<uint32_t>(
                        std::min<uint64_t>(dims.layers, std::numeric_limits<uint32_t>::max()));
                acc.add_launches(layer_launches); // attention kernel
                acc.add_launches(layer_launches); // FFN kernel
                break;
            }
            case RooflineOp::Compression:
            case RooflineOp::Decompression:
                break; // handled above
        }
    }

    if (acc.overflow) {
        result.code = RooflineCode::Overflow;
        return result;
    }

    uint64_t weight_bytes = 0;
    uint64_t kv_bytes = 0;
    uint64_t activation_bytes = 0;
    if (!elems_to_bytes(acc.weight_elems, weight_spec.bytes_per_element, weight_bytes) ||
        !elems_to_bytes(acc.kv_elems, kv_spec.bytes_per_element, kv_bytes) ||
        !elems_to_bytes(acc.activation_elems, activation_spec.bytes_per_element,
                        activation_bytes)) {
        result.code = RooflineCode::Overflow;
        return result;
    }

    uint64_t macs = acc.macs;
    if (workload.macs_override != 0) {
        macs = workload.macs_override;
    }
    if (workload.weight_bytes_override != 0) {
        weight_bytes = workload.weight_bytes_override;
    }
    if (workload.kv_bytes_override != 0) {
        kv_bytes = workload.kv_bytes_override;
    }

    uint64_t flops = 0;
    if (!mul_u64(macs, 2u, flops)) {
        result.code = RooflineCode::Overflow;
        return result;
    }

    uint64_t total_bytes = 0;
    if (!add_u64(weight_bytes, kv_bytes, total_bytes) ||
        !add_u64(total_bytes, activation_bytes, total_bytes) ||
        !add_u64(total_bytes, acc.io_bytes, total_bytes)) {
        result.code = RooflineCode::Overflow;
        return result;
    }

    result.code = RooflineCode::Ok;
    result.macs = macs;
    result.flops = flops;
    result.weight_bytes = weight_bytes;
    result.kv_bytes = kv_bytes;
    result.activation_bytes = activation_bytes;
    result.io_bytes = acc.io_bytes;
    result.total_bytes = total_bytes;
    result.launches = acc.launches == 0 ? 1u : acc.launches;
    return result;
}

// -----------------------------------------------------------------------------
// Estimate
// -----------------------------------------------------------------------------

RooflineEstimate roofline_estimate(const RooflineHardware & hardware,
                                  const RooflineModel & model,
                                  const RooflineWorkload & workload,
                                  double time_limit_us) {
    RooflineEstimate estimate;
    estimate.op = workload.op;

    if (!hardware.present) {
        estimate.code = RooflineCode::MissingHardware;
        return estimate;
    }
    if (hardware.kind == RooflineHardwareKind::Unknown) {
        estimate.code = RooflineCode::UnknownHardware;
        return estimate;
    }
    if (!std::isfinite(hardware.compute_tflops) ||
        !std::isfinite(hardware.bandwidth_gbps) ||
        !std::isfinite(hardware.kernel_efficiency) ||
        !std::isfinite(hardware.launch_overhead_us) ||
        !std::isfinite(hardware.energy_pj_per_flop) ||
        !std::isfinite(hardware.energy_pj_per_byte) ||
        !std::isfinite(hardware.energy_pj_per_launch) ||
        !std::isfinite(time_limit_us)) {
        estimate.code = RooflineCode::NonFinite;
        return estimate;
    }
    if (!(hardware.compute_tflops > 0.0) || !(hardware.bandwidth_gbps > 0.0) ||
        !(hardware.kernel_efficiency > 0.0) || hardware.kernel_efficiency > 1.0 ||
        hardware.launch_overhead_us < 0.0 ||
        hardware.energy_pj_per_flop < 0.0 ||
        hardware.energy_pj_per_byte < 0.0 ||
        hardware.energy_pj_per_launch < 0.0) {
        estimate.code = RooflineCode::InvalidHardware;
        return estimate;
    }
    if (time_limit_us < 0.0) {
        estimate.code = RooflineCode::InvalidArgument;
        return estimate;
    }

    const RooflineWork work = roofline_derive_work(model, workload);
    if (work.code != RooflineCode::Ok) {
        estimate.code = work.code;
        return estimate;
    }

    estimate.macs = work.macs;
    estimate.flops = work.flops;
    estimate.weight_bytes = work.weight_bytes;
    estimate.kv_bytes = work.kv_bytes;
    estimate.activation_bytes = work.activation_bytes;
    estimate.io_bytes = work.io_bytes;
    estimate.total_bytes = work.total_bytes;
    estimate.launches = work.launches;

    const double compute_peak = hardware.compute_tflops * 1.0e12 * hardware.kernel_efficiency;
    const double memory_peak = hardware.bandwidth_gbps * 1.0e9;

    estimate.compute_time_us = static_cast<double>(work.flops) / compute_peak * 1.0e6;
    estimate.memory_time_us = static_cast<double>(work.total_bytes) / memory_peak * 1.0e6;
    estimate.launch_time_us = static_cast<double>(work.launches) * hardware.launch_overhead_us;
    estimate.predicted_time_us =
            std::max(estimate.compute_time_us, estimate.memory_time_us) +
            estimate.launch_time_us;

    estimate.arithmetic_intensity = work.total_bytes != 0
            ? static_cast<double>(work.flops) / static_cast<double>(work.total_bytes)
            : 0.0;
    estimate.ridge_point = compute_peak / memory_peak;

    const double compute_us = estimate.compute_time_us;
    const double memory_us = estimate.memory_time_us;
    const double launch_us = estimate.launch_time_us;
    const double slower_bound = std::max(compute_us, memory_us);
    if (slower_bound <= 0.0) {
        estimate.bottleneck = launch_us > 0.0 ? RooflineBottleneck::Launch
                                             : RooflineBottleneck::Unknown;
    } else if (launch_us > slower_bound) {
        estimate.bottleneck = RooflineBottleneck::Launch;
    } else if (std::fabs(compute_us - memory_us) <=
               kRooflineBalanceTolerance * slower_bound) {
        estimate.bottleneck = RooflineBottleneck::Balanced;
    } else {
        estimate.bottleneck = compute_us > memory_us ? RooflineBottleneck::Compute
                                                    : RooflineBottleneck::Memory;
    }

    if (estimate.predicted_time_us > 0.0) {
        const double seconds = estimate.predicted_time_us * 1.0e-6;
        estimate.compute_utilization = std::min(
                1.0, static_cast<double>(work.flops) / seconds / compute_peak);
        estimate.memory_utilization = std::min(
                1.0, static_cast<double>(work.total_bytes) / seconds / memory_peak);
    }

    estimate.energy_pj = static_cast<double>(work.flops) * hardware.energy_pj_per_flop +
                         static_cast<double>(work.total_bytes) * hardware.energy_pj_per_byte +
                         static_cast<double>(work.launches) * hardware.energy_pj_per_launch;
    if (!std::isfinite(estimate.energy_pj)) {
        estimate.energy_pj = 0.0;
        estimate.energy_nj = 0.0;
        estimate.code = RooflineCode::Overflow;
        return estimate;
    }
    estimate.energy_nj = estimate.energy_pj / 1000.0;

    estimate.required_memory_bytes =
            static_cast<double>(work.weight_bytes) +
            static_cast<double>(work.kv_bytes) +
            static_cast<double>(work.activation_bytes) +
            static_cast<double>(work.io_bytes);

    if (hardware.memory_bytes != 0 &&
        estimate.required_memory_bytes > static_cast<double>(hardware.memory_bytes)) {
        estimate.memory_fits = false;
        estimate.code = RooflineCode::InsufficientMemory;
    } else if (time_limit_us > 0.0 && estimate.predicted_time_us > time_limit_us) {
        estimate.code = RooflineCode::ComputeLimit;
    }

    return estimate;
}

// -----------------------------------------------------------------------------
// Canonical receipts
// -----------------------------------------------------------------------------

std::string roofline_estimate_canonical(const RooflineEstimate & estimate) {
    std::string out = "roofline-estimate-v" + fmt_u32(kRooflineReportVersion);
    out += "|op="; out += roofline_op_name(estimate.op);
    out += "|code="; out += roofline_code_name(estimate.code);
    out += "|bottleneck="; out += roofline_bottleneck_name(estimate.bottleneck);
    out += "|macs="; out += fmt_u64(estimate.macs);
    out += "|flops="; out += fmt_u64(estimate.flops);
    out += "|weight_bytes="; out += fmt_u64(estimate.weight_bytes);
    out += "|kv_bytes="; out += fmt_u64(estimate.kv_bytes);
    out += "|activation_bytes="; out += fmt_u64(estimate.activation_bytes);
    out += "|io_bytes="; out += fmt_u64(estimate.io_bytes);
    out += "|total_bytes="; out += fmt_u64(estimate.total_bytes);
    out += "|launches="; out += fmt_u32(estimate.launches);
    out += "|arithmetic_intensity="; out += fmt_double(estimate.arithmetic_intensity);
    out += "|ridge_point="; out += fmt_double(estimate.ridge_point);
    out += "|compute_time_us="; out += fmt_double(estimate.compute_time_us);
    out += "|memory_time_us="; out += fmt_double(estimate.memory_time_us);
    out += "|launch_time_us="; out += fmt_double(estimate.launch_time_us);
    out += "|predicted_time_us="; out += fmt_double(estimate.predicted_time_us);
    out += "|compute_utilization="; out += fmt_double(estimate.compute_utilization);
    out += "|memory_utilization="; out += fmt_double(estimate.memory_utilization);
    out += "|energy_pj="; out += fmt_double(estimate.energy_pj);
    out += "|energy_nj="; out += fmt_double(estimate.energy_nj);
    out += "|required_memory_bytes="; out += fmt_double(estimate.required_memory_bytes);
    out += "|memory_fits="; out += fmt_bool(estimate.memory_fits);
    return out;
}

std::string roofline_estimate_digest(const RooflineEstimate & estimate) {
    return "sha256:" + sha256_hex(roofline_estimate_canonical(estimate));
}

bool roofline_estimate_verify(const RooflineEstimate & estimate,
                             const std::string & digest) {
    return digest == roofline_estimate_digest(estimate);
}

RooflineReport roofline_make_report(const RooflineEstimate & estimate) {
    RooflineReport report;
    report.estimate = estimate;
    report.canonical = roofline_estimate_canonical(estimate);
    report.digest = "sha256:" + sha256_hex(report.canonical);
    return report;
}

RooflineCode roofline_report_status(const RooflineReport & report) {
    const std::string expected = roofline_estimate_canonical(report.estimate);
    if (report.canonical != expected ||
        report.digest != "sha256:" + sha256_hex(expected)) {
        return RooflineCode::TamperedReceipt;
    }
    return report.estimate.code;
}

// -----------------------------------------------------------------------------
// Calibration
// -----------------------------------------------------------------------------

namespace {

std::string calibration_canonical(const RooflineCalibration & result) {
    std::string out = "roofline-calibration-v" + fmt_u32(kRooflineReportVersion);
    out += "|code="; out += roofline_code_name(result.code);
    out += "|points="; out += fmt_u32(result.points);
    out += "|valid_points="; out += fmt_u32(result.valid_points);
    out += "|tolerance="; out += fmt_double(result.tolerance);
    out += "|roofline_mean_rel_error="; out += fmt_double(result.roofline_mean_rel_error);
    out += "|roofline_max_rel_error="; out += fmt_double(result.roofline_max_rel_error);
    out += "|flops_only_mean_rel_error="; out += fmt_double(result.flops_only.mean_rel_error);
    out += "|flops_only_max_rel_error="; out += fmt_double(result.flops_only.max_rel_error);
    out += "|bytes_only_mean_rel_error="; out += fmt_double(result.bytes_only.mean_rel_error);
    out += "|bytes_only_max_rel_error="; out += fmt_double(result.bytes_only.max_rel_error);
    out += "|roofline_within_tolerance="; out += fmt_bool(result.roofline_within_tolerance);
    out += "|roofline_beats_flops_only="; out += fmt_bool(result.roofline_beats_flops_only);
    out += "|roofline_beats_bytes_only="; out += fmt_bool(result.roofline_beats_bytes_only);
    out += "|roofline_beats_both="; out += fmt_bool(result.roofline_beats_both);
    return out;
}

void finalize_calibration(RooflineCalibration & result) {
    result.canonical = calibration_canonical(result);
    result.digest = "sha256:" + sha256_hex(result.canonical);
}

double relative_error(double predicted, double measured) {
    return std::fabs(predicted - measured) / measured;
}

} // namespace

RooflineCalibration roofline_calibrate(
        const RooflineHardware & hardware,
        const RooflineModel & model,
        const std::vector<RooflineMicrobenchPoint> & points,
        double tolerance) {
    RooflineCalibration result;
    result.tolerance = tolerance;
    result.flops_only.name = "flops-only";
    result.bytes_only.name = "bytes-only";

    if (!std::isfinite(tolerance) || tolerance <= 0.0) {
        result.code = RooflineCode::InvalidArgument;
        finalize_calibration(result);
        return result;
    }
    if (points.size() > std::numeric_limits<uint32_t>::max()) {
        result.code = RooflineCode::Overflow;
        finalize_calibration(result);
        return result;
    }
    result.points = static_cast<uint32_t>(points.size());
    if (points.empty()) {
        result.code = RooflineCode::NoData;
        finalize_calibration(result);
        return result;
    }

    double roofline_sum = 0.0, roofline_max = 0.0;
    double flops_sum = 0.0, flops_max = 0.0;
    double bytes_sum = 0.0, bytes_max = 0.0;
    uint32_t valid = 0;
    RooflineCode first_error = RooflineCode::Ok;

    for (const RooflineMicrobenchPoint & point : points) {
        if (!std::isfinite(point.measured_us)) {
            result.code = RooflineCode::NonFinite;
            finalize_calibration(result);
            return result;
        }
        if (point.measured_us <= 0.0) {
            result.code = RooflineCode::InvalidArgument;
            finalize_calibration(result);
            return result;
        }

        const RooflineEstimate estimate = roofline_estimate(hardware, model, point.workload);
        if (estimate.code != RooflineCode::Ok || !(estimate.predicted_time_us > 0.0)) {
            if (first_error == RooflineCode::Ok) {
                first_error = estimate.code != RooflineCode::Ok ? estimate.code
                                                              : RooflineCode::NoData;
            }
            continue;
        }

        ++valid;
        const double measured = point.measured_us;
        const double roofline_err = relative_error(estimate.predicted_time_us, measured);
        const double flops_err = relative_error(
                estimate.compute_time_us + estimate.launch_time_us, measured);
        const double bytes_err = relative_error(
                estimate.memory_time_us + estimate.launch_time_us, measured);

        roofline_sum += roofline_err;
        roofline_max = std::max(roofline_max, roofline_err);
        flops_sum += flops_err;
        flops_max = std::max(flops_max, flops_err);
        bytes_sum += bytes_err;
        bytes_max = std::max(bytes_max, bytes_err);
    }

    result.valid_points = valid;
    if (valid == 0) {
        result.code = first_error != RooflineCode::Ok ? first_error : RooflineCode::NoData;
        finalize_calibration(result);
        return result;
    }

    const double denom = static_cast<double>(valid);
    result.roofline_mean_rel_error = roofline_sum / denom;
    result.roofline_max_rel_error = roofline_max;
    result.flops_only.mean_rel_error = flops_sum / denom;
    result.flops_only.max_rel_error = flops_max;
    result.bytes_only.mean_rel_error = bytes_sum / denom;
    result.bytes_only.max_rel_error = bytes_max;

    result.roofline_within_tolerance = result.roofline_max_rel_error <= tolerance;
    result.roofline_beats_flops_only =
            result.roofline_mean_rel_error < result.flops_only.mean_rel_error;
    result.roofline_beats_bytes_only =
            result.roofline_mean_rel_error < result.bytes_only.mean_rel_error;
    result.roofline_beats_both = result.roofline_beats_flops_only &&
                                result.roofline_beats_bytes_only;
    result.code = RooflineCode::Ok;
    finalize_calibration(result);
    return result;
}

bool roofline_calibration_verify(const RooflineCalibration & result,
                                const std::string & digest) {
    return result.canonical == calibration_canonical(result) &&
           digest == "sha256:" + sha256_hex(result.canonical);
}

} // namespace roofline
} // namespace cyber_llama
