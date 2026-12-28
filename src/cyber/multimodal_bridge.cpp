// Deterministic multimodal projector / bridge prototype (cyber-llama).
//
// Classic deterministic CPU policy + math layer with C++17 standard library
// only. No RNG, no llama/ggml dependency, no quantum algorithm and no claim of
// quantum speedup or physical spacetime dimensions.

#include "cyber_llama/multimodal_bridge.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string>
#include <utility>
#include <vector>

namespace cyber_llama {
namespace mmbridge {

// -----------------------------------------------------------------------------
// Vocabulary and status strings
// -----------------------------------------------------------------------------

const char * mm_status_reason(MmStatus status) noexcept {
    switch (status) {
        case MmStatus::Ok:                   return "OK";
        case MmStatus::InvalidArgument:      return "RED:invalid-argument";
        case MmStatus::NonFinite:            return "RED:non-finite";
        case MmStatus::ShapeMismatch:        return "RED:shape-mismatch";
        case MmStatus::DimensionMismatch:    return "RED:dimension-mismatch";
        case MmStatus::UnsupportedModality:  return "NODATA:unsupported-modality";
        case MmStatus::MissingProjector:     return "NODATA:missing-projector";
        case MmStatus::ContextOverrun:       return "RED:context-overrun";
        case MmStatus::TokenBudgetExceeded:  return "RED:token-budget-exceeded";
        case MmStatus::TileBudgetExceeded:   return "RED:tile-budget-exceeded";
        case MmStatus::TamperDetected:       return "RED:tamper-detected";
        case MmStatus::RightsDenied:         return "RED:rights-denied";
        case MmStatus::GateDenied:           return "RED:gate-denied";
        case MmStatus::NormOutOfRange:       return "RED:norm-out-of-range";
        case MmStatus::UnsupportedProjector: return "NODATA:unsupported-projector";
    }
    return "RED:unknown-status";
}

const char * mm_execution_class() noexcept {
    return "classical-cpu-deterministic";
}

const char * modality_name(Modality modality) noexcept {
    switch (modality) {
        case Modality::Image: return "image";
        case Modality::Audio: return "audio";
        case Modality::Video: return "video";
        case Modality::Unknown: return "unknown";
    }
    return "unknown";
}

const char * alignment_method_name(AlignmentMethod method) noexcept {
    switch (method) {
        case AlignmentMethod::LinearPatch:  return "linear-patch";
        case AlignmentMethod::MlpResampler: return "mlp-resampler";
        case AlignmentMethod::MeanPool:     return "mean-pool";
        case AlignmentMethod::SpatialMerge: return "spatial-merge";
    }
    return "unknown";
}

const char * merge_method_name(MergeMethod method) noexcept {
    switch (method) {
        case MergeMethod::Prefix:     return "prefix";
        case MergeMethod::Interleave: return "interleave";
        case MergeMethod::Splice:     return "splice";
    }
    return "unknown";
}

const char * projector_architecture_name(ProjectorArchitecture arch) noexcept {
    switch (arch) {
        case ProjectorArchitecture::Linear: return "linear";
        case ProjectorArchitecture::Mlp:    return "mlp";
    }
    return "unknown";
}

const char * projector_tensor_type_name(ProjectorTensorType type) noexcept {
    switch (type) {
        case ProjectorTensorType::F32:  return "f32";
        case ProjectorTensorType::F16:  return "f16";
        case ProjectorTensorType::BF16: return "bf16";
        case ProjectorTensorType::Q8_0: return "q8_0";
    }
    return "unknown";
}

uint32_t projector_tensor_bits(ProjectorTensorType type) noexcept {
    switch (type) {
        case ProjectorTensorType::F32:  return 32;
        case ProjectorTensorType::F16:  return 16;
        case ProjectorTensorType::BF16: return 16;
        case ProjectorTensorType::Q8_0: return 8;
    }
    return 0;
}

bool modality_permitted(const ModalityRights & rights, Modality modality) noexcept {
    switch (modality) {
        case Modality::Image: return rights.allow_image;
        case Modality::Audio: return rights.allow_audio;
        case Modality::Video: return rights.allow_video;
        case Modality::Unknown: return false;
    }
    return false;
}

// -----------------------------------------------------------------------------
// Self-contained SHA-256 (FIPS 180-4)
// -----------------------------------------------------------------------------

namespace {

struct Sha256Ctx {
    uint32_t h[8];
    uint8_t block[64];
    size_t block_len;
    uint64_t total_len;

    Sha256Ctx() : block_len(0), total_len(0) {
        h[0] = 0x6a09e667u;
        h[1] = 0xbb67ae85u;
        h[2] = 0x3c6ef372u;
        h[3] = 0xa54ff53au;
        h[4] = 0x510e527fu;
        h[5] = 0x9b05688cu;
        h[6] = 0x1f83d9abu;
        h[7] = 0x5be0cd19u;
    }

    static uint32_t rotr(uint32_t x, uint32_t n) {
        return (x >> n) | (x << (32u - n));
    }

    void transform(const uint8_t * p) {
        static const uint32_t k[64] = {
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
            w[i] = (static_cast<uint32_t>(p[4 * i]) << 24)
                 | (static_cast<uint32_t>(p[4 * i + 1]) << 16)
                 | (static_cast<uint32_t>(p[4 * i + 2]) << 8)
                 | static_cast<uint32_t>(p[4 * i + 3]);
        }
        for (int i = 16; i < 64; ++i) {
            const uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            const uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = h[0], b = h[1], c = h[2], d = h[3];
        uint32_t e = h[4], f = h[5], g = h[6], hh = h[7];
        for (int i = 0; i < 64; ++i) {
            const uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            const uint32_t ch = (e & f) ^ ((~e) & g);
            const uint32_t temp1 = hh + S1 + ch + k[i] + w[i];
            const uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t temp2 = S0 + maj;
            hh = g; g = f; f = e; e = d + temp1;
            d = c; c = b; b = a; a = temp1 + temp2;
        }
        h[0] += a; h[1] += b; h[2] += c; h[3] += d;
        h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
    }

    void update(const uint8_t * data, size_t len) {
        total_len += static_cast<uint64_t>(len);
        while (len > 0) {
            const size_t take = std::min<size_t>(64u - block_len, len);
            std::memcpy(block + block_len, data, take);
            block_len += take;
            data += take;
            len -= take;
            if (block_len == 64u) {
                transform(block);
                block_len = 0;
            }
        }
    }

    void finish(uint8_t out[32]) {
        const uint64_t bit_len = total_len * 8u;
        uint8_t pad = 0x80u;
        update(&pad, 1u);
        uint8_t zero = 0u;
        while (block_len != 56u) {
            update(&zero, 1u);
        }
        uint8_t len_be[8];
        for (int i = 0; i < 8; ++i) {
            len_be[i] = static_cast<uint8_t>((bit_len >> (56 - 8 * i)) & 0xffu);
        }
        update(len_be, 8u);
        for (int i = 0; i < 8; ++i) {
            out[4 * i]     = static_cast<uint8_t>((h[i] >> 24) & 0xffu);
            out[4 * i + 1] = static_cast<uint8_t>((h[i] >> 16) & 0xffu);
            out[4 * i + 2] = static_cast<uint8_t>((h[i] >> 8) & 0xffu);
            out[4 * i + 3] = static_cast<uint8_t>(h[i] & 0xffu);
        }
    }
};

std::string hex_from_digest(const uint8_t digest[32]) {
    static const char * hex = "0123456789abcdef";
    std::string out;
    out.resize(64u);
    for (size_t i = 0; i < 32u; ++i) {
        out[2 * i]     = hex[(digest[i] >> 4u) & 0x0fu];
        out[2 * i + 1] = hex[digest[i] & 0x0fu];
    }
    return out;
}

// -----------------------------------------------------------------------------
// Small canonical / serialization helpers
// -----------------------------------------------------------------------------

std::string json_escape(const std::string & s) {
    std::string out;
    out.reserve(s.size() + 8u);
    for (unsigned char c : s) {
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20u) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(c));
                    out += buf;
                } else {
                    out.push_back(static_cast<char>(c));
                }
                break;
        }
    }
    return out;
}

const char * bool_token(bool v) noexcept {
    return v ? "true" : "false";
}

void append_u32_le(std::string & out, uint32_t v) {
    out.push_back(static_cast<char>(v & 0xffu));
    out.push_back(static_cast<char>((v >> 8u) & 0xffu));
    out.push_back(static_cast<char>((v >> 16u) & 0xffu));
    out.push_back(static_cast<char>((v >> 24u) & 0xffu));
}

void append_f32_le(std::string & out, float f) {
    uint32_t bits = 0;
    std::memcpy(&bits, &f, sizeof(bits));
    append_u32_le(out, bits);
}

bool all_finite_vec(const std::vector<float> & v) {
    for (float x : v) {
        if (!std::isfinite(x)) {
            return false;
        }
    }
    return true;
}

// -----------------------------------------------------------------------------
// Projector metadata
// -----------------------------------------------------------------------------

bool tensor_bytes_for_count(
        ProjectorTensorType type,
        uint64_t count,
        uint64_t & out_bytes) noexcept {
    const uint32_t bits = projector_tensor_bits(type);
    if (bits == 0) {
        return false;
    }
    if (type == ProjectorTensorType::Q8_0) {
        // 32 elements per block, 34 bytes per block (fp16 scale + 32 int8).
        const uint64_t blocks = (count + 31u) / 32u;
        if (blocks > (std::numeric_limits<uint64_t>::max() / 34u)) {
            return false;
        }
        out_bytes = blocks * 34u;
        return true;
    }
    const uint64_t bytes_per_elem = static_cast<uint64_t>(bits / 8u);
    if (count > (std::numeric_limits<uint64_t>::max() / bytes_per_elem)) {
        return false;
    }
    out_bytes = count * bytes_per_elem;
    return true;
}

bool add_u64(uint64_t a, uint64_t b, uint64_t & out) noexcept {
    if (a > (std::numeric_limits<uint64_t>::max() - b)) {
        return false;
    }
    out = a + b;
    return true;
}

MmStatus validate_projector_spec_structure(const ProjectorSpec & spec) noexcept {
    if (!spec.present) {
        return MmStatus::MissingProjector;
    }
    if (spec.architecture != ProjectorArchitecture::Linear &&
        spec.architecture != ProjectorArchitecture::Mlp) {
        return MmStatus::UnsupportedProjector;
    }
    if (projector_tensor_bits(spec.weight_type) == 0) {
        return MmStatus::UnsupportedProjector;
    }
    if (spec.in_dim == 0 || spec.out_dim == 0 ||
        spec.in_dim > kMaxMmDim || spec.out_dim > kMaxMmDim) {
        return MmStatus::ShapeMismatch;
    }
    if (spec.architecture == ProjectorArchitecture::Linear) {
        if (spec.mlp_hidden != 0) {
            return MmStatus::ShapeMismatch;
        }
    } else {
        if (spec.mlp_hidden == 0 || spec.mlp_hidden > kMaxMmMlpHidden) {
            return MmStatus::ShapeMismatch;
        }
    }
    uint64_t bytes = 0;
    const MmStatus st = projector_expected_tensor_bytes(spec, bytes);
    if (st != MmStatus::Ok) {
        return st;
    }
    if (spec.tensor_bytes != 0 && spec.tensor_bytes != bytes) {
        return MmStatus::ShapeMismatch;
    }
    return MmStatus::Ok;
}

} // namespace

MmStatus projector_expected_tensor_bytes(
        const ProjectorSpec & spec,
        uint64_t & out_bytes) noexcept {
    out_bytes = 0;
    if (!spec.present) {
        return MmStatus::MissingProjector;
    }
    if (spec.architecture != ProjectorArchitecture::Linear &&
        spec.architecture != ProjectorArchitecture::Mlp) {
        return MmStatus::UnsupportedProjector;
    }
    if (projector_tensor_bits(spec.weight_type) == 0) {
        return MmStatus::UnsupportedProjector;
    }
    if (spec.in_dim == 0 || spec.out_dim == 0 ||
        spec.in_dim > kMaxMmDim || spec.out_dim > kMaxMmDim) {
        return MmStatus::ShapeMismatch;
    }

    uint64_t elems_w1 = 0;
    uint64_t elems_w2 = 0;
    uint64_t elems_b1 = 0;
    uint64_t elems_b2 = 0;
    if (spec.architecture == ProjectorArchitecture::Linear) {
        if (spec.mlp_hidden != 0) {
            return MmStatus::ShapeMismatch;
        }
        elems_w1 = static_cast<uint64_t>(spec.out_dim) * spec.in_dim;
        elems_b1 = spec.has_bias ? static_cast<uint64_t>(spec.out_dim) : 0u;
    } else {
        if (spec.mlp_hidden == 0 || spec.mlp_hidden > kMaxMmMlpHidden) {
            return MmStatus::ShapeMismatch;
        }
        elems_w1 = static_cast<uint64_t>(spec.mlp_hidden) * spec.in_dim;
        elems_w2 = static_cast<uint64_t>(spec.out_dim) * spec.mlp_hidden;
        elems_b1 = spec.has_bias ? static_cast<uint64_t>(spec.mlp_hidden) : 0u;
        elems_b2 = spec.has_bias ? static_cast<uint64_t>(spec.out_dim) : 0u;
    }

    uint64_t total_elems = 0;
    if (!add_u64(elems_w1, elems_w2, total_elems) ||
        !add_u64(total_elems, elems_b1, total_elems) ||
        !add_u64(total_elems, elems_b2, total_elems)) {
        return MmStatus::ShapeMismatch;
    }
    if (total_elems > kMaxMmTensorElements) {
        return MmStatus::ShapeMismatch;
    }

    uint64_t b_w1 = 0, b_w2 = 0, b_b1 = 0, b_b2 = 0;
    if (!tensor_bytes_for_count(spec.weight_type, elems_w1, b_w1) ||
        !tensor_bytes_for_count(spec.weight_type, elems_w2, b_w2) ||
        !tensor_bytes_for_count(spec.weight_type, elems_b1, b_b1) ||
        !tensor_bytes_for_count(spec.weight_type, elems_b2, b_b2)) {
        return MmStatus::ShapeMismatch;
    }
    uint64_t total_bytes = 0;
    if (!add_u64(b_w1, b_w2, total_bytes) ||
        !add_u64(total_bytes, b_b1, total_bytes) ||
        !add_u64(total_bytes, b_b2, total_bytes)) {
        return MmStatus::ShapeMismatch;
    }
    out_bytes = total_bytes;
    return MmStatus::Ok;
}

std::string projector_spec_canonical_json(const ProjectorSpec & spec) {
    std::string s;
    s.reserve(256u);
    s += "{\"schema\":\"cyber.multimodal_bridge.projector.v1\"";
    s += ",\"present\":";
    s += bool_token(spec.present);
    s += ",\"architecture\":\"";
    s += projector_architecture_name(spec.architecture);
    s += "\",\"weight_type\":\"";
    s += projector_tensor_type_name(spec.weight_type);
    s += "\",\"in_dim\":";
    s += std::to_string(spec.in_dim);
    s += ",\"out_dim\":";
    s += std::to_string(spec.out_dim);
    s += ",\"mlp_hidden\":";
    s += std::to_string(spec.mlp_hidden);
    s += ",\"has_bias\":";
    s += bool_token(spec.has_bias);
    s += ",\"tensor_bytes\":";
    s += std::to_string(spec.tensor_bytes);
    s += "}";
    return s;
}

std::string projector_spec_sha(const ProjectorSpec & spec) {
    return mm_sha256_hex(projector_spec_canonical_json(spec));
}

MmStatus validate_projector_spec(const ProjectorSpec & spec) {
    const MmStatus st = validate_projector_spec_structure(spec);
    if (st != MmStatus::Ok) {
        return st;
    }
    if (!spec.tensor_sha.empty() && spec.tensor_sha != projector_spec_sha(spec)) {
        return MmStatus::TamperDetected;
    }
    return MmStatus::Ok;
}

MmStatus bind_projector_spec(ProjectorSpec & spec) {
    const MmStatus st = validate_projector_spec_structure(spec);
    if (st != MmStatus::Ok) {
        return st;
    }
    spec.tensor_sha = projector_spec_sha(spec);
    return MmStatus::Ok;
}

// -----------------------------------------------------------------------------
// Planning helpers
// -----------------------------------------------------------------------------

namespace {

MmStatus derive_raw_tokens(
        const ModalityDescriptor & desc,
        uint32_t & out_raw) noexcept {
    out_raw = 0;
    uint64_t raw = 0;
    switch (desc.modality) {
        case Modality::Image: {
            if (desc.frames != 1 || desc.width == 0 || desc.height == 0 ||
                desc.patch_size == 0) {
                return MmStatus::ShapeMismatch;
            }
            const uint64_t cols =
                    (static_cast<uint64_t>(desc.width) + desc.patch_size - 1u) /
                    desc.patch_size;
            const uint64_t rows =
                    (static_cast<uint64_t>(desc.height) + desc.patch_size - 1u) /
                    desc.patch_size;
            raw = cols * rows;
            break;
        }
        case Modality::Video: {
            if (desc.frames == 0 || desc.frames > kMaxMmFrames ||
                desc.width == 0 || desc.height == 0 || desc.patch_size == 0) {
                return MmStatus::ShapeMismatch;
            }
            const uint64_t cols =
                    (static_cast<uint64_t>(desc.width) + desc.patch_size - 1u) /
                    desc.patch_size;
            const uint64_t rows =
                    (static_cast<uint64_t>(desc.height) + desc.patch_size - 1u) /
                    desc.patch_size;
            raw = cols * rows * static_cast<uint64_t>(desc.frames);
            break;
        }
        case Modality::Audio: {
            if (desc.frames != 1 || desc.sample_count == 0 ||
                desc.audio_frame_stride == 0) {
                return MmStatus::ShapeMismatch;
            }
            raw = (static_cast<uint64_t>(desc.sample_count) +
                   desc.audio_frame_stride - 1u) / desc.audio_frame_stride;
            break;
        }
        default:
            return MmStatus::UnsupportedModality;
    }
    if (raw == 0 || raw > kMaxMmPatchCount) {
        return MmStatus::ShapeMismatch;
    }
    if (desc.patch_count != 0 && desc.patch_count != raw) {
        return MmStatus::ShapeMismatch;
    }
    out_raw = static_cast<uint32_t>(raw);
    return MmStatus::Ok;
}

uint64_t count_tile_positions(uint64_t extent, uint64_t tile, uint64_t step) noexcept {
    if (tile >= extent) {
        return 1;
    }
    return 1u + ((extent - tile) + step - 1u) / step;
}

MmStatus build_tiles(
        const ModalityDescriptor & desc,
        const TileConfig & cfg,
        uint32_t projected_tokens,
        std::vector<TilePlacement> & out_tiles,
        uint32_t & out_count) {
    out_tiles.clear();
    out_count = 0;

    if (desc.modality == Modality::Audio) {
        TilePlacement t;
        t.index = 0;
        t.frame = 0;
        t.x = 0;
        t.y = 0;
        t.w = desc.sample_count;
        t.h = 1;
        t.token_offset = 0;
        t.token_count = projected_tokens;
        out_tiles.push_back(t);
        out_count = 1;
        return MmStatus::Ok;
    }

    const bool single_tile =
            cfg.tile_size == 0 ||
            (cfg.tile_size >= desc.width && cfg.tile_size >= desc.height);
    if (!single_tile) {
        if (cfg.tile_overlap >= cfg.tile_size) {
            return MmStatus::InvalidArgument;
        }
    }

    uint64_t x_count = 1;
    uint64_t y_count = 1;
    uint64_t step = 0;
    if (!single_tile) {
        step = static_cast<uint64_t>(cfg.tile_size) - cfg.tile_overlap;
        x_count = count_tile_positions(desc.width, cfg.tile_size, step);
        y_count = count_tile_positions(desc.height, cfg.tile_size, step);
    }

    uint64_t spatial = 0;
    if (x_count != 0 && y_count > (std::numeric_limits<uint64_t>::max() / x_count)) {
        return MmStatus::TileBudgetExceeded;
    }
    spatial = x_count * y_count;
    uint64_t total = 0;
    if (spatial != 0 && desc.frames > (std::numeric_limits<uint64_t>::max() / spatial)) {
        return MmStatus::TileBudgetExceeded;
    }
    total = spatial * desc.frames;

    if (total == 0 || total > kMaxMmTiles || total > cfg.max_tiles) {
        return MmStatus::TileBudgetExceeded;
    }

    out_tiles.reserve(static_cast<size_t>(total));
    for (uint32_t frame = 0; frame < desc.frames; ++frame) {
        if (single_tile) {
            TilePlacement t;
            t.frame = frame;
            t.x = 0;
            t.y = 0;
            t.w = desc.width;
            t.h = desc.height;
            out_tiles.push_back(t);
            continue;
        }
        for (uint32_t yi = 0; yi < y_count; ++yi) {
            const uint64_t y = static_cast<uint64_t>(yi) * step;
            for (uint32_t xi = 0; xi < x_count; ++xi) {
                const uint64_t x = static_cast<uint64_t>(xi) * step;
                TilePlacement t;
                t.frame = frame;
                t.x = static_cast<uint32_t>(x);
                t.y = static_cast<uint32_t>(y);
                t.w = static_cast<uint32_t>(
                        std::min<uint64_t>(cfg.tile_size, desc.width - x));
                t.h = static_cast<uint32_t>(
                        std::min<uint64_t>(cfg.tile_size, desc.height - y));
                out_tiles.push_back(t);
            }
        }
    }

    const uint32_t count = static_cast<uint32_t>(out_tiles.size());
    const uint32_t base = projected_tokens / count;
    const uint32_t rem = projected_tokens % count;
    uint32_t offset = 0;
    for (uint32_t i = 0; i < count; ++i) {
        out_tiles[i].index = i;
        out_tiles[i].token_offset = offset;
        out_tiles[i].token_count = base + (i < rem ? 1u : 0u);
        offset += out_tiles[i].token_count;
    }
    out_count = count;
    return MmStatus::Ok;
}

std::string tile_canonical_json(const TilePlacement & t) {
    std::string s;
    s.reserve(160u);
    s += "{\"index\":";
    s += std::to_string(t.index);
    s += ",\"frame\":";
    s += std::to_string(t.frame);
    s += ",\"x\":";
    s += std::to_string(t.x);
    s += ",\"y\":";
    s += std::to_string(t.y);
    s += ",\"w\":";
    s += std::to_string(t.w);
    s += ",\"h\":";
    s += std::to_string(t.h);
    s += ",\"token_offset\":";
    s += std::to_string(t.token_offset);
    s += ",\"token_count\":";
    s += std::to_string(t.token_count);
    s += "}";
    return s;
}

} // namespace

// -----------------------------------------------------------------------------
// Planning
// -----------------------------------------------------------------------------

MmStatus plan_multimodal(
        const ModalityDescriptor & desc,
        const ProjectorSpec & projector,
        const TextModelInfo & text,
        const TileConfig & tiles,
        const ModalityRights & rights,
        const MultimodalPolicy & policy,
        ModalityPlan & out,
        const std::string & expected_projector_sha) {
    out = ModalityPlan{};
    out.modality = desc.modality;
    out.alignment = desc.alignment;
    out.merge = desc.merge;
    out.text_tokens = text.text_tokens;
    out.reserve_tokens = text.reserve_tokens;
    out.n_ctx = text.n_ctx;
    out.frames = desc.frames;
    out.embed_dim = desc.embed_dim;
    out.hidden_dim = text.hidden_dim;
    out.token_budget = desc.token_budget;

    auto fail = [&](MmStatus st) -> MmStatus {
        out.status = st;
        out.reason = mm_status_reason(st);
        out.allowed = false;
        out.projected_tokens = 0;
        out.plan_sha = mm_plan_sha(out);
        return st;
    };

    // 1. Modality.
    if (desc.modality != Modality::Image &&
        desc.modality != Modality::Audio &&
        desc.modality != Modality::Video) {
        return fail(MmStatus::UnsupportedModality);
    }
    out.gate_mask |= kMmGateModality;

    // 2. Vocabulary enums.
    switch (desc.alignment) {
        case AlignmentMethod::LinearPatch:
        case AlignmentMethod::MlpResampler:
        case AlignmentMethod::MeanPool:
        case AlignmentMethod::SpatialMerge:
            break;
        default:
            return fail(MmStatus::InvalidArgument);
    }
    switch (desc.merge) {
        case MergeMethod::Prefix:
        case MergeMethod::Interleave:
        case MergeMethod::Splice:
            break;
        default:
            return fail(MmStatus::InvalidArgument);
    }

    // 3. Descriptor geometry / shape.
    if (desc.merge_factor == 0 || desc.merge_factor > kMaxMmMergeFactor) {
        return fail(MmStatus::InvalidArgument);
    }
    if (desc.embed_dim == 0 || desc.embed_dim > kMaxMmDim) {
        return fail(MmStatus::ShapeMismatch);
    }
    uint32_t raw_tokens = 0;
    {
        const MmStatus st = derive_raw_tokens(desc, raw_tokens);
        if (st != MmStatus::Ok) {
            return fail(st);
        }
    }

    // 4. Text model envelope.
    if (text.hidden_dim == 0 || text.hidden_dim > kMaxMmDim || text.n_ctx == 0) {
        return fail(MmStatus::InvalidArgument);
    }

    // 5. Projector presence / spec integrity.
    {
        const MmStatus st = validate_projector_spec(projector);
        if (st != MmStatus::Ok) {
            return fail(st);
        }
    }
    out.gate_mask |= kMmGateProjector;
    out.projector_sha = projector_spec_sha(projector);

    // 6. Alignment/architecture consistency and dimension compatibility.
    if (desc.alignment == AlignmentMethod::MlpResampler &&
        projector.architecture != ProjectorArchitecture::Mlp) {
        return fail(MmStatus::ShapeMismatch);
    }
    if (desc.alignment == AlignmentMethod::LinearPatch &&
        projector.architecture != ProjectorArchitecture::Linear) {
        return fail(MmStatus::ShapeMismatch);
    }
    if (projector.in_dim != desc.embed_dim ||
        projector.out_dim != text.hidden_dim) {
        return fail(MmStatus::DimensionMismatch);
    }
    out.gate_mask |= kMmGateDimension;

    // 7. Expected projector tamper binding.
    if (!expected_projector_sha.empty() &&
        expected_projector_sha != out.projector_sha) {
        return fail(MmStatus::TamperDetected);
    }

    // 8. Rights / signed-command gating.
    if (policy.require_rights) {
        if (!modality_permitted(rights, desc.modality)) {
            return fail(MmStatus::RightsDenied);
        }
    }
    out.gate_mask |= kMmGateRights;
    if (policy.require_signed_command && !policy.signed_command) {
        return fail(MmStatus::GateDenied);
    }
    out.gate_mask |= kMmGateSignedCommand;

    // 9. Merge factor and budget.
    const uint64_t divisor =
            (desc.modality == Modality::Audio)
                    ? static_cast<uint64_t>(desc.merge_factor)
                    : static_cast<uint64_t>(desc.merge_factor) * desc.merge_factor;
    const uint32_t merged_tokens = static_cast<uint32_t>(
            (static_cast<uint64_t>(raw_tokens) + divisor - 1u) / divisor);

    if (desc.token_budget != 0 && merged_tokens > desc.token_budget) {
        return fail(MmStatus::TokenBudgetExceeded);
    }
    if (policy.max_total_modality_tokens != 0 &&
        merged_tokens > policy.max_total_modality_tokens) {
        return fail(MmStatus::TokenBudgetExceeded);
    }
    out.gate_mask |= kMmGateTokenBudget;

    // 10. Context window.
    if (text.text_tokens > text.n_ctx ||
        text.reserve_tokens > text.n_ctx - text.text_tokens) {
        return fail(MmStatus::ContextOverrun);
    }
    const uint32_t remaining_before = text.n_ctx - text.text_tokens - text.reserve_tokens;
    if (merged_tokens > remaining_before) {
        return fail(MmStatus::ContextOverrun);
    }
    uint32_t effective_budget = remaining_before;
    if (desc.token_budget != 0 && desc.token_budget < effective_budget) {
        effective_budget = desc.token_budget;
    }
    if (policy.max_total_modality_tokens != 0 &&
        policy.max_total_modality_tokens < effective_budget) {
        effective_budget = policy.max_total_modality_tokens;
    }
    out.gate_mask |= kMmGateContext;

    // 11. Tile placement and token chunking.
    std::vector<TilePlacement> plan_tiles;
    uint32_t tile_count = 0;
    {
        const MmStatus st = build_tiles(desc, tiles, merged_tokens, plan_tiles, tile_count);
        if (st != MmStatus::Ok) {
            return fail(st);
        }
    }
    out.gate_mask |= kMmGateTileBudget;

    out.raw_tokens = raw_tokens;
    out.merged_tokens = merged_tokens;
    out.projected_tokens = merged_tokens;
    out.context_remaining = remaining_before - merged_tokens;
    out.token_budget = effective_budget;
    out.tile_count = tile_count;
    out.tiles = std::move(plan_tiles);
    out.allowed = true;
    out.status = MmStatus::Ok;
    out.reason = mm_status_reason(MmStatus::Ok);
    out.plan_sha = mm_plan_sha(out);
    return MmStatus::Ok;
}

MmStatus plan_text_only_control(
        const ModalityDescriptor & desc,
        const TextModelInfo & text,
        ModalityPlan & out) {
    out = ModalityPlan{};
    out.text_only_control = true;
    out.modality = desc.modality;
    out.alignment = desc.alignment;
    out.merge = desc.merge;
    out.text_tokens = text.text_tokens;
    out.reserve_tokens = text.reserve_tokens;
    out.n_ctx = text.n_ctx;
    out.frames = desc.frames;
    out.embed_dim = desc.embed_dim;
    out.hidden_dim = text.hidden_dim;

    auto fail = [&](MmStatus st) -> MmStatus {
        out.status = st;
        out.reason = mm_status_reason(st);
        out.allowed = false;
        out.projected_tokens = 0;
        out.plan_sha = mm_plan_sha(out);
        return st;
    };

    if (text.hidden_dim == 0 || text.hidden_dim > kMaxMmDim || text.n_ctx == 0) {
        return fail(MmStatus::InvalidArgument);
    }
    if (text.text_tokens > text.n_ctx ||
        text.reserve_tokens > text.n_ctx - text.text_tokens) {
        return fail(MmStatus::ContextOverrun);
    }
    const uint32_t remaining = text.n_ctx - text.text_tokens - text.reserve_tokens;
    out.context_remaining = remaining;
    out.token_budget = remaining;
    out.gate_mask = kMmGateContext;
    out.allowed = true;
    out.status = MmStatus::Ok;
    out.reason = mm_status_reason(MmStatus::Ok);
    out.plan_sha = mm_plan_sha(out);
    return MmStatus::Ok;
}

std::string plan_canonical_json(const ModalityPlan & plan) {
    std::string s;
    s.reserve(512u + plan.tiles.size() * 128u);
    s += "{\"schema\":\"cyber.multimodal_bridge.plan.v1\"";
    s += ",\"status\":";
    s += std::to_string(static_cast<int32_t>(plan.status));
    s += ",\"reason\":\"";
    s += json_escape(plan.reason);
    s += "\",\"text_only_control\":";
    s += bool_token(plan.text_only_control);
    s += ",\"allowed\":";
    s += bool_token(plan.allowed);
    s += ",\"modality\":\"";
    s += modality_name(plan.modality);
    s += "\",\"alignment\":\"";
    s += alignment_method_name(plan.alignment);
    s += "\",\"merge\":\"";
    s += merge_method_name(plan.merge);
    s += "\",\"raw_tokens\":";
    s += std::to_string(plan.raw_tokens);
    s += ",\"merged_tokens\":";
    s += std::to_string(plan.merged_tokens);
    s += ",\"projected_tokens\":";
    s += std::to_string(plan.projected_tokens);
    s += ",\"text_tokens\":";
    s += std::to_string(plan.text_tokens);
    s += ",\"reserve_tokens\":";
    s += std::to_string(plan.reserve_tokens);
    s += ",\"n_ctx\":";
    s += std::to_string(plan.n_ctx);
    s += ",\"context_remaining\":";
    s += std::to_string(plan.context_remaining);
    s += ",\"token_budget\":";
    s += std::to_string(plan.token_budget);
    s += ",\"tile_count\":";
    s += std::to_string(plan.tile_count);
    s += ",\"frames\":";
    s += std::to_string(plan.frames);
    s += ",\"embed_dim\":";
    s += std::to_string(plan.embed_dim);
    s += ",\"hidden_dim\":";
    s += std::to_string(plan.hidden_dim);
    s += ",\"gate_mask\":";
    s += std::to_string(plan.gate_mask);
    s += ",\"projector_sha\":\"";
    s += json_escape(plan.projector_sha);
    s += "\",\"tiles\":[";
    for (size_t i = 0; i < plan.tiles.size(); ++i) {
        if (i != 0) {
            s += ",";
        }
        s += tile_canonical_json(plan.tiles[i]);
    }
    s += "]}";
    return s;
}

std::string mm_plan_sha(const ModalityPlan & plan) {
    return mm_sha256_hex(plan_canonical_json(plan));
}

MmStatus verify_plan(const ModalityPlan & plan) {
    if (plan.plan_sha.empty() || plan.plan_sha != mm_plan_sha(plan)) {
        return MmStatus::TamperDetected;
    }
    return MmStatus::Ok;
}

// -----------------------------------------------------------------------------
// Projection math
// -----------------------------------------------------------------------------

namespace {

MmStatus validate_weights_structure(const ProjectionWeights & weights) {
    if (!weights.spec.present) {
        return MmStatus::MissingProjector;
    }
    const MmStatus spec_st = validate_projector_spec(weights.spec);
    if (spec_st != MmStatus::Ok) {
        return spec_st;
    }

    uint64_t w1_elems = 0, w2_elems = 0, b1_elems = 0, b2_elems = 0;
    if (weights.spec.architecture == ProjectorArchitecture::Linear) {
        w1_elems = static_cast<uint64_t>(weights.spec.out_dim) * weights.spec.in_dim;
        b1_elems = weights.spec.has_bias ? weights.spec.out_dim : 0u;
    } else {
        w1_elems = static_cast<uint64_t>(weights.spec.mlp_hidden) * weights.spec.in_dim;
        w2_elems = static_cast<uint64_t>(weights.spec.out_dim) * weights.spec.mlp_hidden;
        b1_elems = weights.spec.has_bias ? weights.spec.mlp_hidden : 0u;
        b2_elems = weights.spec.has_bias ? weights.spec.out_dim : 0u;
    }

    if (weights.w1.size() != w1_elems ||
        weights.w2.size() != w2_elems ||
        weights.b1.size() != b1_elems ||
        weights.b2.size() != b2_elems) {
        return MmStatus::ShapeMismatch;
    }
    if (!all_finite_vec(weights.w1) || !all_finite_vec(weights.w2) ||
        !all_finite_vec(weights.b1) || !all_finite_vec(weights.b2)) {
        return MmStatus::NonFinite;
    }
    return MmStatus::Ok;
}

MmStatus fail_projection(
        ProjectionReport & rep,
        MmStatus st,
        std::vector<float> & out,
        ProjectionReport * report) {
    out.clear();
    rep.status = st;
    rep.reason = mm_status_reason(st);
    rep.all_finite = false;
    if (report != nullptr) {
        *report = rep;
    }
    return st;
}

} // namespace

std::string projection_weights_sha(const ProjectionWeights & weights) {
    std::string pre = projector_spec_canonical_json(weights.spec);
    const std::vector<const std::vector<float> *> vecs = {
            &weights.w1, &weights.b1, &weights.w2, &weights.b2};
    for (const std::vector<float> * v : vecs) {
        append_u32_le(pre, static_cast<uint32_t>(v->size()));
        for (float f : *v) {
            append_f32_le(pre, f);
        }
    }
    return mm_sha256_hex(pre);
}

MmStatus validate_projection_weights(const ProjectionWeights & weights) {
    const MmStatus st = validate_weights_structure(weights);
    if (st != MmStatus::Ok) {
        return st;
    }
    if (!weights.sha256.empty() && weights.sha256 != projection_weights_sha(weights)) {
        return MmStatus::TamperDetected;
    }
    return MmStatus::Ok;
}

MmStatus bind_projection_weights(ProjectionWeights & weights) {
    const MmStatus st = validate_weights_structure(weights);
    if (st != MmStatus::Ok) {
        return st;
    }
    weights.sha256 = projection_weights_sha(weights);
    return MmStatus::Ok;
}

std::string projection_output_sha(const std::vector<float> & out) {
    std::string pre;
    pre.reserve(out.size() * 4u);
    for (float f : out) {
        append_f32_le(pre, f);
    }
    return mm_sha256_hex(pre);
}

MmStatus project_tokens(
        const ProjectionWeights & weights,
        const float * input,
        uint32_t n_tokens,
        const ProjectionGuard & guard,
        std::vector<float> & out,
        ProjectionReport * report) {
    out.clear();
    ProjectionReport rep;
    rep.status = MmStatus::InvalidArgument;
    rep.reason = mm_status_reason(MmStatus::InvalidArgument);
    rep.n_tokens = n_tokens;
    rep.in_dim = weights.spec.in_dim;
    rep.out_dim = weights.spec.out_dim;

    if (input == nullptr || n_tokens == 0 || n_tokens > kMaxMmProjectTokens) {
        return fail_projection(rep, MmStatus::InvalidArgument, out, report);
    }
    {
        const MmStatus st = validate_projection_weights(weights);
        if (st != MmStatus::Ok) {
            return fail_projection(rep, st, out, report);
        }
    }
    const uint64_t in_elems =
            static_cast<uint64_t>(n_tokens) * weights.spec.in_dim;
    const uint64_t out_elems =
            static_cast<uint64_t>(n_tokens) * weights.spec.out_dim;
    if (in_elems > kMaxMmTensorElements || out_elems > kMaxMmTensorElements) {
        return fail_projection(rep, MmStatus::InvalidArgument, out, report);
    }

    if (guard.check_norm_scale) {
        if (!std::isfinite(guard.max_weight_abs) || guard.max_weight_abs <= 0.0 ||
            !std::isfinite(guard.max_input_l2_norm) || guard.max_input_l2_norm < 0.0 ||
            !std::isfinite(guard.max_output_abs) || guard.max_output_abs <= 0.0 ||
            !std::isfinite(guard.max_output_l2_norm) || guard.max_output_l2_norm < 0.0) {
            return fail_projection(rep, MmStatus::InvalidArgument, out, report);
        }
    }

    rep.weights_sha = projection_weights_sha(weights);

    if (guard.check_norm_scale) {
        const auto check_weight_abs = [&](const std::vector<float> & v) -> bool {
            for (float f : v) {
                if (std::fabs(static_cast<double>(f)) > guard.max_weight_abs) {
                    return false;
                }
            }
            return true;
        };
        if (!check_weight_abs(weights.w1) || !check_weight_abs(weights.w2) ||
            !check_weight_abs(weights.b1) || !check_weight_abs(weights.b2)) {
            return fail_projection(rep, MmStatus::NormOutOfRange, out, report);
        }
    }

    const bool is_mlp = weights.spec.architecture == ProjectorArchitecture::Mlp;
    const uint32_t in_dim = weights.spec.in_dim;
    const uint32_t out_dim = weights.spec.out_dim;
    const uint32_t hidden = weights.spec.mlp_hidden;
    const bool has_bias = weights.spec.has_bias;

    std::vector<double> x(static_cast<size_t>(in_dim));
    std::vector<double> h(static_cast<size_t>(is_mlp ? hidden : 0u));

    for (uint32_t t = 0; t < n_tokens; ++t) {
        const float * row = input + static_cast<size_t>(t) * in_dim;
        double in_sq = 0.0;
        for (uint32_t i = 0; i < in_dim; ++i) {
            if (!std::isfinite(row[i])) {
                return fail_projection(rep, MmStatus::NonFinite, out, report);
            }
            x[i] = static_cast<double>(row[i]);
            in_sq += x[i] * x[i];
        }
        if (!std::isfinite(in_sq)) {
            return fail_projection(rep, MmStatus::NonFinite, out, report);
        }
        const double in_l2 = std::sqrt(in_sq);
        if (in_l2 > rep.input_l2_max) {
            rep.input_l2_max = in_l2;
        }
        if (guard.check_norm_scale && guard.max_input_l2_norm > 0.0 &&
            in_l2 > guard.max_input_l2_norm) {
            return fail_projection(rep, MmStatus::NormOutOfRange, out, report);
        }

        if (is_mlp) {
            for (uint32_t j = 0; j < hidden; ++j) {
                double acc = has_bias ? static_cast<double>(weights.b1[j]) : 0.0;
                const float * wrow = weights.w1.data() + static_cast<size_t>(j) * in_dim;
                for (uint32_t i = 0; i < in_dim; ++i) {
                    acc += static_cast<double>(wrow[i]) * x[i];
                }
                if (!std::isfinite(acc)) {
                    return fail_projection(rep, MmStatus::NonFinite, out, report);
                }
                const double hv = std::tanh(acc);
                if (!std::isfinite(hv)) {
                    return fail_projection(rep, MmStatus::NonFinite, out, report);
                }
                h[j] = hv;
            }
        }

        out.resize(out_elems);
        float * out_row = out.data() + static_cast<size_t>(t) * out_dim;
        double out_sq = 0.0;
        for (uint32_t o = 0; o < out_dim; ++o) {
            double acc = 0.0;
            if (!is_mlp) {
                acc = has_bias ? static_cast<double>(weights.b1[o]) : 0.0;
                const float * wrow = weights.w1.data() + static_cast<size_t>(o) * in_dim;
                for (uint32_t i = 0; i < in_dim; ++i) {
                    acc += static_cast<double>(wrow[i]) * x[i];
                }
            } else {
                acc = has_bias ? static_cast<double>(weights.b2[o]) : 0.0;
                const float * wrow = weights.w2.data() + static_cast<size_t>(o) * hidden;
                for (uint32_t j = 0; j < hidden; ++j) {
                    acc += static_cast<double>(wrow[j]) * h[j];
                }
            }
            if (!std::isfinite(acc)) {
                return fail_projection(rep, MmStatus::NonFinite, out, report);
            }
            const double abs_v = std::fabs(acc);
            if (abs_v > rep.output_abs_max) {
                rep.output_abs_max = abs_v;
            }
            if (guard.check_norm_scale && abs_v > guard.max_output_abs) {
                return fail_projection(rep, MmStatus::NormOutOfRange, out, report);
            }
            const float yf = static_cast<float>(acc);
            if (!std::isfinite(yf)) {
                return fail_projection(rep, MmStatus::NonFinite, out, report);
            }
            out_row[o] = yf;
            out_sq += static_cast<double>(yf) * static_cast<double>(yf);
        }
        if (!std::isfinite(out_sq)) {
            return fail_projection(rep, MmStatus::NonFinite, out, report);
        }
        const double out_l2 = std::sqrt(out_sq);
        if (out_l2 > rep.output_l2_max) {
            rep.output_l2_max = out_l2;
        }
        if (guard.check_norm_scale && guard.max_output_l2_norm > 0.0 &&
            out_l2 > guard.max_output_l2_norm) {
            return fail_projection(rep, MmStatus::NormOutOfRange, out, report);
        }
    }

    rep.status = MmStatus::Ok;
    rep.reason = mm_status_reason(MmStatus::Ok);
    rep.all_finite = true;
    rep.output_sha = projection_output_sha(out);
    if (report != nullptr) {
        *report = rep;
    }
    return MmStatus::Ok;
}

// -----------------------------------------------------------------------------
// Canonical JSON / receipts
// -----------------------------------------------------------------------------

std::string mm_sha256_hex(const void * data, size_t len) {
    Sha256Ctx ctx;
    if (len > 0 && data != nullptr) {
        ctx.update(static_cast<const uint8_t *>(data), len);
    }
    uint8_t digest[32];
    ctx.finish(digest);
    return hex_from_digest(digest);
}

std::string mm_sha256_hex(const std::string & data) {
    return mm_sha256_hex(data.data(), data.size());
}

namespace {

std::string receipt_json(const MultimodalReceipt & r, bool include_sha) {
    std::string s;
    s.reserve(640u);
    s += "{\"schema\":\"cyber.multimodal_bridge.receipt.v1\"";
    s += ",\"status\":";
    s += std::to_string(static_cast<int32_t>(r.status));
    s += ",\"reason\":\"";
    s += json_escape(r.reason);
    s += "\",\"allowed\":";
    s += bool_token(r.allowed);
    s += ",\"text_only_control\":";
    s += bool_token(r.text_only_control);
    s += ",\"modality\":\"";
    s += modality_name(r.modality);
    s += "\",\"alignment\":\"";
    s += alignment_method_name(r.alignment);
    s += "\",\"merge\":\"";
    s += merge_method_name(r.merge);
    s += "\",\"raw_tokens\":";
    s += std::to_string(r.raw_tokens);
    s += ",\"projected_tokens\":";
    s += std::to_string(r.projected_tokens);
    s += ",\"text_tokens\":";
    s += std::to_string(r.text_tokens);
    s += ",\"reserve_tokens\":";
    s += std::to_string(r.reserve_tokens);
    s += ",\"n_ctx\":";
    s += std::to_string(r.n_ctx);
    s += ",\"context_remaining\":";
    s += std::to_string(r.context_remaining);
    s += ",\"token_budget\":";
    s += std::to_string(r.token_budget);
    s += ",\"tile_count\":";
    s += std::to_string(r.tile_count);
    s += ",\"gate_mask\":";
    s += std::to_string(r.gate_mask);
    s += ",\"projector_sha\":\"";
    s += json_escape(r.projector_sha);
    s += "\",\"plan_sha\":\"";
    s += json_escape(r.plan_sha);
    s += "\"";
    if (include_sha) {
        s += ",\"receipt_sha\":\"";
        s += json_escape(r.receipt_sha);
        s += "\"";
    }
    s += "}";
    return s;
}

} // namespace

MmStatus emit_plan_receipt(
        const ModalityPlan & plan,
        MultimodalReceipt & out) {
    out = MultimodalReceipt{};
    const MmStatus verify = verify_plan(plan);
    if (verify != MmStatus::Ok) {
        out.status = MmStatus::TamperDetected;
        out.reason = mm_status_reason(MmStatus::TamperDetected);
        out.allowed = false;
        out.text_only_control = plan.text_only_control;
        out.modality = plan.modality;
        out.alignment = plan.alignment;
        out.merge = plan.merge;
        out.text_tokens = plan.text_tokens;
        out.reserve_tokens = plan.reserve_tokens;
        out.n_ctx = plan.n_ctx;
        out.projector_sha = plan.projector_sha;
        out.plan_sha = plan.plan_sha;
        out.receipt_sha = mm_sha256_hex(receipt_json(out, false));
        return MmStatus::TamperDetected;
    }

    out.status = plan.status;
    out.reason = plan.reason.empty() ? mm_status_reason(plan.status) : plan.reason;
    out.allowed = plan.allowed;
    out.text_only_control = plan.text_only_control;
    out.modality = plan.modality;
    out.alignment = plan.alignment;
    out.merge = plan.merge;
    out.raw_tokens = plan.raw_tokens;
    out.projected_tokens = plan.projected_tokens;
    out.text_tokens = plan.text_tokens;
    out.reserve_tokens = plan.reserve_tokens;
    out.n_ctx = plan.n_ctx;
    out.context_remaining = plan.context_remaining;
    out.token_budget = plan.token_budget;
    out.tile_count = plan.tile_count;
    out.gate_mask = plan.gate_mask;
    out.projector_sha = plan.projector_sha;
    out.plan_sha = plan.plan_sha;
    out.receipt_sha = mm_sha256_hex(receipt_json(out, false));
    return out.status;
}

std::string receipt_canonical_json(const MultimodalReceipt & receipt) {
    return receipt_json(receipt, true);
}

} // namespace mmbridge
} // namespace cyber_llama
