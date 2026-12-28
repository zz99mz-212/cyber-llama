// SPDX-License-Identifier: MIT
// Provenance-Declaration: cyber-llama fork addition (commit 128a487c7, module kv_polar_gpu; rights MIT-llama-fork; base LICENSE MIT, NOTICE.cyber.md).
// Origin: standard-engineering (Vulkan compute decoder tool for the PTQ v1 wire).
// Clean-room: authored for cyber-llama from published algorithms, standard mathematics, public specifications and concept-level design notes; no third-party or sibling-repository code copied (NOTICE.cyber.md section 2).
// Provenance note: author declaration observed on disk; not an independent legal attestation.
// tools/kv-polar-gpu: a real Vulkan compute decoder for PolarTurboQuant (PTQ v1).
//
// CLASSICAL ONLY. This tool takes a PTQ v1 wire (produced by the read-only CPU
// codec), validates it with ptq_wire_spans(), builds per-block prefix tables
// from the wire's own metadata stream, uploads metadata/codes/rotation to the
// GPU and runs three Vulkan compute shaders:
//
//   1. ptq_dequant.comp   : per-block metadata parse + LSB-first unpack +
//                           scalar/residual/raw dequant into the rotated domain
//   2. ptq_rotate.comp    : x = R^T y, the inverse orthogonal rotation per
//                           (row, head) with R built by ptq_make_rotation()
//   3. ptq_attention.comp : scores = K K^T / sqrt(dim) on the dequantized keys
//
// Every result is validated against the CPU codec (ptq_decode) and/or against
// explicit CPU twins (bit-exact where the arithmetic is identical, a documented
// tolerance where the reduction order differs). Tamper/truncation/non-finite
// guards are exercised too.
//
// No quantum algorithm, quantum speedup or hardware claim is made. The GPU is
// used only for classical f32 arithmetic.

#include "cyber_llama/kv_polar_codec.hpp"

#include <vulkan/vulkan.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <map>
#include <memory>
#include <numeric>
#include <string>
#include <thread>
#include <vector>

#include "spv_embed.h"

namespace ptq = cyber_llama::ptq;

namespace {

// -----------------------------------------------------------------------------
// Small utilities
// -----------------------------------------------------------------------------

[[noreturn]] void die(const std::string & msg) {
    std::fprintf(stderr, "RED:%s\n", msg.c_str());
    std::exit(2);
}

bool read_file(const std::string & path, std::vector<uint8_t> & out) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    f.seekg(0, std::ios::end);
    const std::streamoff n = f.tellg();
    if (n < 0) return false;
    f.seekg(0, std::ios::beg);
    out.resize(static_cast<size_t>(n));
    if (n > 0) f.read(reinterpret_cast<char *>(out.data()), n);
    return static_cast<bool>(f) || f.eof();
}

std::string sha256_hex(const void * p, size_t n) { return ptq::ptq_sha256_hex(p, n); }

uint16_t rd_u16(const uint8_t * p) {
    return static_cast<uint16_t>(p[0] | (p[1] << 8));
}
uint32_t rd_u32(const uint8_t * p) {
    return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) | (static_cast<uint32_t>(p[3]) << 24);
}

std::string json_escape(const std::string & s) {
    std::string o;
    o.reserve(s.size() + 8);
    for (char c : s) {
        switch (c) {
            case '"': o += "\\\""; break;
            case '\\': o += "\\\\"; break;
            case '\n': o += "\\n"; break;
            case '\r': o += "\\r"; break;
            case '\t': o += "\\t"; break;
            default:
                if (static_cast<unsigned char>(c) < 0x20) {
                    char b[8];
                    std::snprintf(b, sizeof(b), "\\u%04x", c);
                    o += b;
                } else {
                    o += c;
                }
        }
    }
    return o;
}
std::string js(const std::string & s) { return "\"" + json_escape(s) + "\""; }

std::string num(double v) {
    if (!std::isfinite(v)) return js(std::isnan(v) ? "NODATA:nan" : "NODATA:inf");
    char b[64];
    std::snprintf(b, sizeof(b), "%.17g", v);
    return b;
}

using Clock = std::chrono::steady_clock;
double us_since(Clock::time_point a) {
    return std::chrono::duration<double, std::micro>(Clock::now() - a).count();
}

double percentile(std::vector<double> v, double p) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    const double idx = p * (v.size() - 1);
    const size_t lo = static_cast<size_t>(std::floor(idx));
    const size_t hi = static_cast<size_t>(std::ceil(idx));
    return v[lo] + (v[hi] - v[lo]) * (idx - lo);
}

// Distribution of repeated samples (never a single number).
struct Dist {
    uint32_t n = 0;
    double min = 0.0, p10 = 0.0, p50 = 0.0, p90 = 0.0, max = 0.0, mean = 0.0;
};
Dist dist_of(const std::vector<double> & v) {
    Dist d;
    d.n = static_cast<uint32_t>(v.size());
    if (v.empty()) return d;
    d.min = *std::min_element(v.begin(), v.end());
    d.max = *std::max_element(v.begin(), v.end());
    d.p10 = percentile(v, 0.10);
    d.p50 = percentile(v, 0.50);
    d.p90 = percentile(v, 0.90);
    double s = 0.0;
    for (double x : v) s += x;
    d.mean = s / static_cast<double>(v.size());
    return d;
}

// Host regime: load average + GPU clock, recorded so noisy timings are
// attributable instead of hidden.
double read_loadavg1() {
    std::ifstream f("/proc/loadavg");
    double a = -1.0, b = 0.0, c = 0.0;
    if (f >> a >> b >> c) return a;
    return -1.0;
}
// Current DPM clock of the discrete GPU (the line marked '*'), in MHz.
// Returns "NODATA:<reason>" when sysfs is unreadable.
std::string read_gpu_clock() {
    for (int card = 0; card < 10; ++card) {
        const std::string p = "/sys/class/drm/card" + std::to_string(card) +
                              "/device/pp_dpm_sclk";
        std::ifstream f(p);
        if (!f) continue;
        std::string line, current;
        while (std::getline(f, line)) {
            if (!line.empty() && line.back() == '*') current = line;
        }
        if (!current.empty()) {
            while (!current.empty() && (current.back() == '*' || current.back() == ' ')) {
                current.pop_back();
            }
            return current;
        }
    }
    return "NODATA:sysfs-unreadable";
}
// Bounded wait for a quieter host. Returns seconds actually waited; records
// the load before/after so a timeout is reported, not hidden.
double wait_for_quiet(double timeout_s, double threshold, double & load_before,
                      double & load_after, bool & reached) {
    const auto t0 = Clock::now();
    load_before = read_loadavg1();
    double load = load_before;
    reached = load >= 0.0 && load <= threshold;
    while (!reached && us_since(t0) < timeout_s * 1e6) {
        std::this_thread::sleep_for(std::chrono::milliseconds(5000));
        load = read_loadavg1();
        reached = load >= 0.0 && load <= threshold;
    }
    load_after = load;
    return us_since(t0) / 1e6;
}

// -----------------------------------------------------------------------------
// CPU scalar twins (identical arithmetic to the codec's documented kernels)
// -----------------------------------------------------------------------------

uint32_t get_code(const uint8_t * p, size_t index, uint8_t bits) {
    const size_t bit = index * bits;
    const size_t byte = bit >> 3;
    const unsigned off = static_cast<unsigned>(bit & 7u);
    uint32_t v = p[byte];
    if (off + bits > 8) v |= static_cast<uint32_t>(p[byte + 1]) << 8;
    return (v >> off) & ((1u << bits) - 1u);
}

float dequant_value(uint32_t code, uint8_t bits, bool asymmetric, float scale,
                    float zero) {
    if (asymmetric) return static_cast<float>(code) * scale + zero;
    const int32_t qmax = static_cast<int32_t>((1u << (bits - 1)) - 1u);
    return static_cast<float>(static_cast<int32_t>(code) - qmax) * scale;
}

float bf16_to_f32(uint16_t v) {
    const uint32_t u = static_cast<uint32_t>(v) << 16;
    float f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

// Same as the codec's rotate_inverse() but with f32 accumulation: the GPU
// reference for the reduction-order comparison.
void cpu_rotate_inverse_f32(const std::vector<float> & r, const float * y,
                           float * x, uint32_t dim) {
    for (uint32_t j = 0; j < dim; ++j) {
        float acc = 0.0f;
        for (uint32_t i = 0; i < dim; ++i) {
            acc += r[static_cast<size_t>(i) * dim + j] * y[i];
        }
        x[j] = acc;
    }
}

// -----------------------------------------------------------------------------
// KVEX0001 capture parser (read-only extracts; same layout as the capture tool)
// -----------------------------------------------------------------------------

struct KvPair {
    uint32_t slot = 0;
    uint32_t head = 0;
    uint32_t tokens = 0;
    uint32_t dim = 0;
    std::vector<float> K;
    std::vector<float> V;
};

struct Fixture {
    std::string name;
    std::string kind;   // OBSERVED-CAPTURED | SYNTHETIC
    std::string source;
    std::string sha256;
    uint64_t file_bytes = 0;
    uint32_t slots = 0;
    uint32_t kv_heads = 0;
    uint32_t head_dim = 0;
    uint32_t tokens = 0;
    uint32_t pairs_total = 0;
    std::vector<KvPair> pairs;
};

bool parse_kvex(const std::vector<uint8_t> & blob, Fixture & fx, std::string & err) {
    constexpr size_t kHeader = 8 + 7 * 4;
    if (blob.size() < kHeader) { err = "RED:truncated"; return false; }
    static const char magic[8] = {'K', 'V', 'E', 'X', '0', '0', '0', '1'};
    if (std::memcmp(blob.data(), magic, 8) != 0) { err = "RED:bad-magic"; return false; }
    uint32_t h[7];
    for (int i = 0; i < 7; ++i) h[i] = rd_u32(blob.data() + 8 + i * 4);
    if (h[0] != 1) { err = "RED:unsupported-version"; return false; }
    fx.slots = h[1];
    fx.tokens = h[2];
    fx.kv_heads = h[3];
    fx.head_dim = h[4];
    const uint32_t v_trans = h[5];
    if (h[6] != 0 || v_trans > 1 || fx.slots == 0 || fx.tokens == 0 ||
        fx.kv_heads == 0 || fx.head_dim == 0) {
        err = "RED:malformed";
        return false;
    }
    const uint64_t width = static_cast<uint64_t>(fx.kv_heads) * fx.head_dim;
    const uint64_t mat = static_cast<uint64_t>(fx.tokens) * width;
    const uint64_t layer_bytes = mat * 2ull * 4ull;
    const uint64_t need = kHeader + static_cast<uint64_t>(fx.slots) * 12ull +
                          static_cast<uint64_t>(fx.slots) * layer_bytes;
    if (need != blob.size()) {
        err = need > blob.size() ? "RED:truncated" : "RED:trailing";
        return false;
    }
    size_t off = kHeader;
    for (uint32_t s = 0; s < fx.slots; ++s) {
        const uint32_t slot = rd_u32(blob.data() + off);
        const uint32_t rows = rd_u32(blob.data() + off + 4);
        const uint32_t cols = rd_u32(blob.data() + off + 8);
        off += 12;
        if (slot != s || rows != fx.tokens || cols != width) { err = "RED:malformed"; return false; }
        const size_t k_base = off;
        const size_t v_base = off + static_cast<size_t>(mat) * 4;
        for (uint32_t hh = 0; hh < fx.kv_heads; ++hh) {
            KvPair p;
            p.slot = s;
            p.head = hh;
            p.tokens = fx.tokens;
            p.dim = fx.head_dim;
            p.K.resize(static_cast<size_t>(rows) * fx.head_dim);
            p.V.resize(static_cast<size_t>(rows) * fx.head_dim);
            for (uint32_t r = 0; r < rows; ++r) {
                const size_t col = static_cast<size_t>(r) * width + hh * fx.head_dim;
                std::memcpy(p.K.data() + static_cast<size_t>(r) * fx.head_dim,
                            blob.data() + k_base + col * 4, fx.head_dim * 4);
                std::memcpy(p.V.data() + static_cast<size_t>(r) * fx.head_dim,
                            blob.data() + v_base + col * 4, fx.head_dim * 4);
            }
            fx.pairs.push_back(std::move(p));
        }
        off += static_cast<size_t>(layer_bytes);
    }
    err = "OK";
    return true;
}

// Deterministic synthetic generator (same LCG family as the CPU bench).
uint64_t g_lcg = 0x50545131BEEF1234ULL;
double next_unit() {
    g_lcg = g_lcg * 6364136223846793005ULL + 1442695040888963407ULL;
    return static_cast<double>(g_lcg >> 11) * (1.0 / 9007199254740992.0);
}
double next_gauss() {
    double u1 = next_unit();
    if (u1 < 1e-12) u1 = 1e-12;
    const double u2 = next_unit();
    return std::sqrt(-2.0 * std::log(u1)) * std::cos(6.283185307179586 * u2);
}

Fixture make_synthetic(const std::string & name, int kind, uint32_t tokens,
                       uint32_t dim, uint32_t heads) {
    Fixture fx;
    fx.name = name;
    fx.kind = "SYNTHETIC";
    fx.source = "deterministic LCG generator in kv_polar_gpu";
    fx.slots = 1;
    fx.kv_heads = heads;
    fx.head_dim = dim;
    fx.tokens = tokens;
    fx.pairs_total = heads;
    for (uint32_t h = 0; h < heads; ++h) {
        KvPair p;
        p.slot = 0;
        p.head = h;
        p.tokens = tokens;
        p.dim = dim;
        const size_t n = static_cast<size_t>(tokens) * dim;
        p.K.resize(n);
        p.V.resize(n);
        for (size_t i = 0; i < n; ++i) {
            double g = next_gauss();
            if (kind == 1) { // heavy tail
                const double u = std::max(next_unit(), 1e-9);
                g = -std::log(u) * (next_unit() < 0.5 ? -1.0 : 1.0);
            } else if (kind == 2) { // outlier channels
                g = next_gauss();
                if ((i % p.dim) == 3 || (i % p.dim) == 17) g *= 20.0;
            } else if (kind == 3) { // low-rank + noise
                g = std::sin(0.07 * i) + 0.5 * std::cos(0.013 * i) + 0.05 * next_gauss();
            }
            p.K[i] = static_cast<float>(g);
            p.V[i] = static_cast<float>(0.7 * g + 0.3 * next_gauss());
        }
        fx.pairs.push_back(std::move(p));
    }
    return fx;
}

// -----------------------------------------------------------------------------
// Block table: a host prefix walk over the validated wire (the codec header
// documents this as the intended GPU layout).
// -----------------------------------------------------------------------------

struct BlockRec {
    uint32_t meta_off = 0;
    uint32_t code_off = 0;
    uint32_t count = 0;
    uint32_t code_bytes = 0;
    uint8_t tag = 0;
    uint8_t bits1 = 0;
    uint8_t bits2 = 0;
    bool asym = false;
    bool has_res = false;
    float scale1 = 0.0f;
    float zero1 = 0.0f;
    float scale2 = 0.0f;
};

struct WireInfo {
    uint32_t elements = 0;
    uint32_t rows = 0;
    uint32_t dim = 0;
    uint32_t heads = 1;
    uint32_t blocks = 0;
    uint32_t block_size = 0;
    uint32_t layer = 0;
    uint32_t head = 0;
    uint32_t seed = 0;
    uint8_t rotation_mode = 0;
    uint8_t quant_mode = 0;
    uint8_t flags = 0;
    uint64_t meta_offset = 0;
    uint64_t meta_bytes = 0;
    uint64_t code_offset = 0;
    uint64_t code_bytes = 0;
    uint64_t wire_bytes = 0;
    uint32_t raw_blocks = 0;
    uint32_t residual_blocks = 0;
    uint32_t bits_min = 0;
    uint32_t bits_max = 0;
    std::vector<BlockRec> table;
};

bool canonical_tail_zero(const uint8_t * p, uint32_t count, uint8_t bits) {
    const uint64_t total = static_cast<uint64_t>(count) * bits;
    const unsigned rem = static_cast<unsigned>(total & 7u);
    if (rem == 0 || bits == 8) return true;
    return (p[total / 8] >> rem) == 0;
}

// Validates the envelope with ptq_wire_spans (checksum + SHA-256) and then walks
// the metadata/code streams exactly as the decoder does. Returns a
// "NODATA:<reason>" / "RED:<reason>" string on failure.
std::string build_wire_info(const std::vector<uint8_t> & wire, WireInfo & wi) {
    ptq::PtqSpans spans;
    const ptq::PtqStatus ps = ptq::ptq_wire_spans(wire.data(), wire.size(), spans);
    if (ps != ptq::PtqStatus::Ok) return ptq::ptq_status_reason(ps);
    if (wire.size() < ptq::kPtqHeaderBytes) return "RED:short-header";
    const uint8_t * h = wire.data();
    wi.flags = h[ptq::kPtqOffsetFlags];
    wi.dim = rd_u16(h + ptq::kPtqOffsetDim);
    wi.block_size = rd_u16(h + ptq::kPtqOffsetBlockSize);
    wi.layer = rd_u16(h + ptq::kPtqOffsetLayer);
    wi.head = rd_u16(h + ptq::kPtqOffsetHead);
    wi.rotation_mode = h[ptq::kPtqOffsetRotationMode];
    wi.quant_mode = h[ptq::kPtqOffsetQuantMode];
    wi.seed = rd_u32(h + ptq::kPtqOffsetSeed);
    wi.elements = rd_u32(h + ptq::kPtqOffsetElements);
    wi.rows = rd_u32(h + ptq::kPtqOffsetRows);
    wi.blocks = rd_u32(h + ptq::kPtqOffsetBlocks);
    wi.heads = rd_u16(h + ptq::kPtqOffsetHeads);
    wi.meta_offset = spans.meta_offset;
    wi.meta_bytes = spans.meta_bytes;
    wi.code_offset = spans.code_offset;
    wi.code_bytes = spans.code_bytes;
    wi.wire_bytes = spans.wire_bytes;
    if (wi.blocks != spans.blocks || wi.block_size != spans.block_size ||
        wi.dim != spans.dim || wi.heads != spans.heads) {
        return "RED:spans-header-disagree";
    }
    if (wi.dim == 0 || wi.heads == 0 || wi.block_size == 0 || wi.blocks == 0) {
        return "RED:bad-shape";
    }
    const uint64_t row_width = static_cast<uint64_t>(wi.dim) * wi.heads;
    if (wi.elements == 0 || wi.elements % row_width != 0 ||
        wi.rows != wi.elements / row_width ||
        wi.blocks != (wi.elements + wi.block_size - 1) / wi.block_size) {
        return "RED:bad-shape";
    }
    if (wi.meta_offset + wi.meta_bytes > wire.size() ||
        wi.code_offset + wi.code_bytes > wire.size()) {
        return "RED:span-out-of-range";
    }
    const uint8_t * meta = wire.data() + wi.meta_offset;
    const uint8_t * codes = wire.data() + wi.code_offset;
    uint64_t mo = 0, co = 0;
    wi.table.clear();
    wi.table.reserve(wi.blocks);
    wi.bits_min = 0xFF;
    wi.bits_max = 0;
    const bool wire_asym = wi.quant_mode == static_cast<uint8_t>(ptq::PtqQuantMode::Asymmetric);
    for (uint32_t bi = 0; bi < wi.blocks; ++bi) {
        const uint32_t start = bi * wi.block_size;
        const uint32_t count = static_cast<uint32_t>(
            std::min<uint64_t>(wi.block_size, static_cast<uint64_t>(wi.elements) - start));
        if (mo >= wi.meta_bytes) return "RED:meta-overrun";
        BlockRec b;
        b.meta_off = static_cast<uint32_t>(wi.meta_offset + mo);
        b.code_off = static_cast<uint32_t>(wi.code_offset + co);
        b.count = count;
        const uint8_t tb = meta[mo++];
        b.tag = tb & 0x3u;
        b.bits1 = (tb >> 2) & 0xFu;
        b.has_res = (tb & (1u << 6)) != 0;
        b.asym = (tb & (1u << 7)) != 0;
        if (b.tag > 2) return "RED:bad-tag";
        if (b.tag == 2) {
            if (b.bits1 != 0 || b.has_res || b.asym) return "RED:bad-raw-meta";
            b.code_bytes = count * 4u;
            if (co + b.code_bytes > wi.code_bytes) return "RED:code-overrun";
            co += b.code_bytes;
            ++wi.raw_blocks;
            wi.table.push_back(b);
            continue;
        }
        if (b.bits1 < 1 || b.bits1 > ptq::kPtqMaxBits) return "RED:bad-bits1";
        if (b.asym != wire_asym) return "RED:asym-flag-mismatch";
        if (mo + 2 > wi.meta_bytes) return "RED:meta-overrun";
        b.scale1 = bf16_to_f32(rd_u16(meta + mo));
        mo += 2;
        if (b.asym) {
            if (mo + 2 > wi.meta_bytes) return "RED:meta-overrun";
            b.zero1 = bf16_to_f32(rd_u16(meta + mo));
            mo += 2;
            if (!std::isfinite(b.zero1)) return "RED:nonfinite-zero";
        }
        if (b.has_res) {
            if (b.tag != 1) return "RED:bad-residual-tag";
            if (mo + 3 > wi.meta_bytes) return "RED:meta-overrun";
            b.bits2 = meta[mo++];
            b.scale2 = bf16_to_f32(rd_u16(meta + mo));
            mo += 2;
            if (b.bits2 < 1 || b.bits2 > ptq::kPtqMaxBits) return "RED:bad-bits2";
            if (!std::isfinite(b.scale2) || b.scale2 < 0.0f) return "RED:nonfinite-scale2";
            ++wi.residual_blocks;
        } else if (b.tag == 1) {
            return "RED:bad-residual-tag";
        }
        if (!std::isfinite(b.scale1) || b.scale1 < 0.0f) return "RED:nonfinite-scale1";
        const uint64_t c1 = (static_cast<uint64_t>(count) * b.bits1 + 7) / 8;
        const uint64_t c2 = b.has_res
            ? (static_cast<uint64_t>(count) * b.bits2 + 7) / 8 : 0;
        if (co + c1 + c2 > wi.code_bytes) return "RED:code-overrun";
        if (!canonical_tail_zero(codes + co, count, b.bits1)) return "RED:noncanonical-bits1";
        if (b.has_res && !canonical_tail_zero(codes + co + c1, count, b.bits2)) {
            return "RED:noncanonical-bits2";
        }
        b.code_bytes = static_cast<uint32_t>(c1 + c2);
        co += b.code_bytes;
        wi.bits_min = std::min<uint32_t>(wi.bits_min, b.bits1);
        wi.bits_max = std::max<uint32_t>(wi.bits_max, b.bits1);
        wi.table.push_back(b);
    }
    if (mo != wi.meta_bytes) return "RED:meta-tiling";
    if (co != wi.code_bytes) return "RED:code-tiling";
    if (wi.bits_min == 0xFF) wi.bits_min = 0;
    return "OK";
}

// CPU rotated-domain dequant replica (the GPU dequant output reference).
void cpu_dequant_rotated(const std::vector<uint8_t> & wire, const WireInfo & wi,
                         std::vector<float> & out) {
    out.assign(wi.elements, 0.0f);
    const uint8_t * meta = wire.data() + wi.meta_offset;
    const uint8_t * codes = wire.data() + wi.code_offset;
    for (uint32_t bi = 0; bi < wi.blocks; ++bi) {
        const BlockRec & b = wi.table[bi];
        const uint32_t start = bi * wi.block_size;
        const uint8_t * mb = meta + (b.meta_off - wi.meta_offset);
        (void)mb;
        const uint8_t * cp = codes + (b.code_off - wi.code_offset);
        if (b.tag == 2) {
            for (uint32_t i = 0; i < b.count; ++i) {
                uint32_t u;
                std::memcpy(&u, cp + static_cast<size_t>(i) * 4, 4);
                float f;
                std::memcpy(&f, &u, 4);
                out[start + i] = f;
            }
            continue;
        }
        const uint64_t c1 = (static_cast<uint64_t>(b.count) * b.bits1 + 7) / 8;
        for (uint32_t i = 0; i < b.count; ++i) {
            float v = dequant_value(get_code(cp, i, b.bits1), b.bits1, b.asym,
                                    b.scale1, b.zero1);
            if (b.has_res) {
                v += dequant_value(get_code(cp + c1, i, b.bits2), b.bits2, false,
                                   b.scale2, 0.0f);
            }
            out[start + i] = v;
        }
    }
}

// -----------------------------------------------------------------------------
// Comparison metrics
// -----------------------------------------------------------------------------

int64_t ordered_bits(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    int32_t i = static_cast<int32_t>(u);
    return i < 0 ? static_cast<int64_t>(INT32_MIN) - i : i;
}

struct Diff {
    uint64_t n = 0;
    uint64_t mismatches = 0;
    double max_abs = 0.0;
    double max_rel = 0.0;
    double rmse = 0.0;
    double rel_fro = 0.0;
    double cosine = 1.0;
    uint64_t max_ulp = 0;
    bool nonfinite = false;
};

Diff compare(const std::vector<float> & a, const std::vector<float> & b) {
    Diff d;
    d.n = std::min(a.size(), b.size());
    if (a.size() != b.size()) d.mismatches += (a.size() > b.size() ? a.size() - b.size()
                                                                  : b.size() - a.size());
    double se = 0.0, sa = 0.0, sb = 0.0, dot = 0.0;
    for (size_t i = 0; i < d.n; ++i) {
        const float x = a[i], y = b[i];
        if (!std::isfinite(x) || !std::isfinite(y)) { d.nonfinite = true; continue; }
        const double diff = std::fabs(static_cast<double>(x) - static_cast<double>(y));
        const double denom = std::max(std::fabs(static_cast<double>(x)), 1e-30);
        d.max_abs = std::max(d.max_abs, diff);
        d.max_rel = std::max(d.max_rel, diff / denom);
        se += diff * diff;
        sa += static_cast<double>(x) * x;
        sb += static_cast<double>(y) * y;
        dot += static_cast<double>(x) * y;
        const uint64_t ulp = static_cast<uint64_t>(
            std::llabs(ordered_bits(x) - ordered_bits(y)));
        d.max_ulp = std::max(d.max_ulp, ulp);
        if (ulp != 0) ++d.mismatches;
    }
    if (d.n) d.rmse = std::sqrt(se / static_cast<double>(d.n));
    if (sa > 0.0) d.rel_fro = std::sqrt(se / sa);
    if (sa > 0.0 && sb > 0.0) d.cosine = dot / std::sqrt(sa * sb);
    return d;
}

// -----------------------------------------------------------------------------
// Vulkan context
// -----------------------------------------------------------------------------

struct GpuInfo {
    std::string name;
    std::string driver_name;
    std::string driver_info;
    uint32_t vendor_id = 0;
    uint32_t device_id = 0;
    uint32_t api_version = 0;
    uint32_t driver_version = 0;
    uint64_t device_memory_bytes = 0;
    bool fp64 = false;
    bool timestamps = false;
    float timestamp_period_ns = 0.0f;
    uint32_t max_workgroup_invocations = 0;
    uint32_t max_shared_memory = 0;
    uint32_t max_storage_buffer_range = 0;
};

std::string vk_version_str(uint32_t v) {
    char b[64];
    std::snprintf(b, sizeof(b), "%u.%u.%u", VK_VERSION_MAJOR(v), VK_VERSION_MINOR(v),
                  VK_VERSION_PATCH(v));
    return b;
}

// Where compute buffers live. Device = DEVICE_LOCAL memory with host-visible
// staging for uploads/readbacks; Host = the old always-mapped coherent path,
// kept as the before/after baseline.
enum class MemMode { Device, Host };
const char * mem_mode_name(MemMode m) {
    return m == MemMode::Device ? "device-local+staging" : "host-visible-coherent";
}

// Allocation accounting, so "minimize host-visible allocations" is measured
// rather than asserted. Staging buffers are transient copies and counted
// separately from persistent compute buffers.
struct MemStats {
    uint64_t device_local_bytes = 0, host_visible_bytes = 0;
    uint32_t device_local_allocs = 0, host_visible_allocs = 0;
    uint64_t staging_bytes = 0;
    uint32_t staging_allocs = 0;
    uint64_t upload_bytes = 0, readback_bytes = 0;
    uint32_t uploads = 0, readbacks = 0;
    void reset() { *this = MemStats{}; }
};

struct Ctx {
    VkInstance instance = VK_NULL_HANDLE;
    VkPhysicalDevice physical = VK_NULL_HANDLE;
    VkDevice device = VK_NULL_HANDLE;
    VkQueue queue = VK_NULL_HANDLE;
    uint32_t queue_family = 0;
    VkCommandPool cmd_pool = VK_NULL_HANDLE;
    VkPhysicalDeviceMemoryProperties mem_props{};
    GpuInfo info;
    VkQueryPool query_pool = VK_NULL_HANDLE;
    uint32_t query_capacity = 0;
    MemMode mem_mode = MemMode::Device;
    mutable MemStats mem;
};

bool has_compute_queue(VkPhysicalDevice pd, uint32_t & family) {
    uint32_t n = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(pd, &n, nullptr);
    std::vector<VkQueueFamilyProperties> q(n);
    vkGetPhysicalDeviceQueueFamilyProperties(pd, &n, q.data());
    for (uint32_t i = 0; i < n; ++i) {
        if ((q[i].queueFlags & VK_QUEUE_COMPUTE_BIT) != 0) { family = i; return true; }
    }
    return false;
}

void init_vulkan(Ctx & ctx, const std::string & want_device) {
    VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    app.pApplicationName = "kv-polar-gpu";
    app.applicationVersion = VK_MAKE_VERSION(1, 0, 0);
    app.pEngineName = "cyber-llama-ptq";
    app.engineVersion = VK_MAKE_VERSION(1, 0, 0);
    app.apiVersion = VK_API_VERSION_1_1;
    VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    ici.pApplicationInfo = &app;
    if (vkCreateInstance(&ici, nullptr, &ctx.instance) != VK_SUCCESS) die("vk-instance");

    uint32_t n = 0;
    vkEnumeratePhysicalDevices(ctx.instance, &n, nullptr);
    if (n == 0) die("no-vulkan-device");
    std::vector<VkPhysicalDevice> devs(n);
    vkEnumeratePhysicalDevices(ctx.instance, &n, devs.data());

    VkPhysicalDevice chosen = VK_NULL_HANDLE;
    std::string chosen_name;
    for (VkPhysicalDevice pd : devs) {
        VkPhysicalDeviceProperties p;
        vkGetPhysicalDeviceProperties(pd, &p);
        const std::string name = p.deviceName;
        if (!want_device.empty()) {
            if (name.find(want_device) != std::string::npos) { chosen = pd; chosen_name = name; break; }
        } else if (name.find("llvmpipe") == std::string::npos) {
            chosen = pd; chosen_name = name;
            if (p.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) break;
        }
    }
    if (chosen == VK_NULL_HANDLE) {
        if (!want_device.empty()) die("NODATA:device-not-found:" + want_device);
        chosen = devs[0];
        VkPhysicalDeviceProperties p;
        vkGetPhysicalDeviceProperties(chosen, &p);
        chosen_name = p.deviceName;
    }
    ctx.physical = chosen;

    VkPhysicalDeviceProperties p;
    vkGetPhysicalDeviceProperties(chosen, &p);
    VkPhysicalDeviceFeatures feats{};
    vkGetPhysicalDeviceFeatures(chosen, &feats);
    ctx.info.name = p.deviceName;
    ctx.info.vendor_id = p.vendorID;
    ctx.info.device_id = p.deviceID;
    ctx.info.api_version = p.apiVersion;
    ctx.info.driver_version = p.driverVersion;
    ctx.info.fp64 = feats.shaderFloat64 == VK_TRUE;
    ctx.info.timestamps = p.limits.timestampComputeAndGraphics == VK_TRUE;
    ctx.info.timestamp_period_ns = p.limits.timestampPeriod;
    ctx.info.max_workgroup_invocations = p.limits.maxComputeWorkGroupInvocations;
    ctx.info.max_shared_memory = p.limits.maxComputeSharedMemorySize;
    ctx.info.max_storage_buffer_range = p.limits.maxStorageBufferRange;

    if (p.apiVersion >= VK_API_VERSION_1_2) {
        VkPhysicalDeviceDriverProperties dp{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES};
        VkPhysicalDeviceProperties2 p2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
        p2.pNext = &dp;
        auto fn = reinterpret_cast<PFN_vkGetPhysicalDeviceProperties2>(
            vkGetInstanceProcAddr(ctx.instance, "vkGetPhysicalDeviceProperties2"));
        if (fn) {
            fn(chosen, &p2);
            ctx.info.driver_name = dp.driverName;
            ctx.info.driver_info = dp.driverInfo;
        }
    }

    vkGetPhysicalDeviceMemoryProperties(chosen, &ctx.mem_props);
    for (uint32_t i = 0; i < ctx.mem_props.memoryHeapCount; ++i) {
        if ((ctx.mem_props.memoryHeaps[i].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) != 0) {
            ctx.info.device_memory_bytes += ctx.mem_props.memoryHeaps[i].size;
        }
    }

    uint32_t family = 0;
    if (!has_compute_queue(chosen, family)) die("no-compute-queue");
    ctx.queue_family = family;
    const float prio = 1.0f;
    VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    qci.queueFamilyIndex = family;
    qci.queueCount = 1;
    qci.pQueuePriorities = &prio;
    VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &qci;
    if (vkCreateDevice(chosen, &dci, nullptr, &ctx.device) != VK_SUCCESS) die("vk-device");
    vkGetDeviceQueue(ctx.device, family, 0, &ctx.queue);

    VkCommandPoolCreateInfo pci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    pci.queueFamilyIndex = family;
    pci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    if (vkCreateCommandPool(ctx.device, &pci, nullptr, &ctx.cmd_pool) != VK_SUCCESS) {
        die("vk-cmd-pool");
    }
    (void)chosen_name;
}

struct Buf {
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    size_t bytes = 0;
    void * mapped = nullptr;
    bool host_visible = false;
    bool device_local = false;
};

// Pick a memory type. Device-local prefers DEVICE_LOCAL without HOST_VISIBLE;
// staging/host buffers need HOST_VISIBLE (+ HOST_COHERENT when offered).
uint32_t find_memory_type(const Ctx & ctx, uint32_t type_bits, bool want_device_local) {
    int best = -1;
    int best_score = -1;
    for (uint32_t i = 0; i < ctx.mem_props.memoryTypeCount; ++i) {
        if ((type_bits & (1u << i)) == 0) continue;
        const VkMemoryPropertyFlags f = ctx.mem_props.memoryTypes[i].propertyFlags;
        const bool host = (f & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) != 0;
        const bool coherent = (f & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) != 0;
        const bool local = (f & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) != 0;
        int score = -1;
        if (want_device_local) {
            if (!host && local) score = 3;
            else if (local && host) score = 2;
            else if (host && coherent) score = 1;
        } else {
            if (host && coherent) score = 2;
            else if (host) score = 1;
        }
        if (score > best_score) { best_score = score; best = static_cast<int>(i); }
    }
    if (best < 0) die(want_device_local ? "no-device-local-memory" : "no-host-visible-memory");
    return static_cast<uint32_t>(best);
}

Buf make_buffer(const Ctx & ctx, size_t bytes, MemMode want,
                VkBufferUsageFlags extra_usage = 0) {
    Buf b;
    if (bytes == 0) bytes = 4;
    b.bytes = bytes;
    VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bci.size = bytes;
    bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | extra_usage;
    bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    if (vkCreateBuffer(ctx.device, &bci, nullptr, &b.buffer) != VK_SUCCESS) die("vk-buffer");
    VkMemoryRequirements req;
    vkGetBufferMemoryRequirements(ctx.device, b.buffer, &req);
    const bool device_possible = want == MemMode::Device;
    VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    ai.allocationSize = req.size;
    ai.memoryTypeIndex = find_memory_type(ctx, req.memoryTypeBits, device_possible);
    const VkMemoryPropertyFlags pf =
        ctx.mem_props.memoryTypes[ai.memoryTypeIndex].propertyFlags;
    b.device_local = (pf & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) != 0;
    b.host_visible = (pf & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) != 0;
    if (vkAllocateMemory(ctx.device, &ai, nullptr, &b.memory) != VK_SUCCESS) die("vk-memory");
    if (vkBindBufferMemory(ctx.device, b.buffer, b.memory, 0) != VK_SUCCESS) die("vk-bind");
    if (b.host_visible) {
        if (vkMapMemory(ctx.device, b.memory, 0, bytes, 0, &b.mapped) != VK_SUCCESS) {
            die("vk-map");
        }
    }
    if ((extra_usage & (VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT)) != 0 &&
        !b.device_local) {
        // staging buffer: transient, counted separately
        ctx.mem.staging_bytes += req.size;
        ctx.mem.staging_allocs += 1;
    } else if (b.device_local) {
        ctx.mem.device_local_bytes += req.size;
        ctx.mem.device_local_allocs += 1;
    } else {
        ctx.mem.host_visible_bytes += req.size;
        ctx.mem.host_visible_allocs += 1;
    }
    return b;
}

[[maybe_unused]] Buf make_buffer(const Ctx & ctx, size_t bytes) {
    return make_buffer(ctx, bytes, ctx.mem_mode);
}

void destroy_buffer(const Ctx & ctx, Buf & b) {
    if (b.mapped) vkUnmapMemory(ctx.device, b.memory);
    if (b.buffer) vkDestroyBuffer(ctx.device, b.buffer, nullptr);
    if (b.memory) vkFreeMemory(ctx.device, b.memory, nullptr);
    b = Buf{};
}

// One-shot transfer submit (setup/readback only, never inside a timed loop).
void copy_and_wait(const Ctx & ctx, VkBuffer src, VkBuffer dst, size_t bytes) {
    VkCommandBufferAllocateInfo cbi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    cbi.commandPool = ctx.cmd_pool;
    cbi.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cbi.commandBufferCount = 1;
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    vkAllocateCommandBuffers(ctx.device, &cbi, &cmd);
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vkBeginCommandBuffer(cmd, &bi);
    VkBufferCopy region{0, 0, bytes};
    vkCmdCopyBuffer(cmd, src, dst, 1, &region);
    vkEndCommandBuffer(cmd);
    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    si.commandBufferCount = 1;
    si.pCommandBuffers = &cmd;
    VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    VkFence fence = VK_NULL_HANDLE;
    vkCreateFence(ctx.device, &fci, nullptr, &fence);
    if (vkQueueSubmit(ctx.queue, 1, &si, fence) != VK_SUCCESS) die("vk-submit-transfer");
    if (vkWaitForFences(ctx.device, 1, &fence, VK_TRUE, UINT64_MAX) != VK_SUCCESS) {
        die("vk-fence-transfer");
    }
    vkDestroyFence(ctx.device, fence, nullptr);
    vkFreeCommandBuffers(ctx.device, ctx.cmd_pool, 1, &cmd);
}

void upload(const Ctx & ctx, Buf & b, const void * data, size_t bytes) {
    if (bytes > b.bytes) die("upload-overrun");
    ctx.mem.upload_bytes += bytes;
    ctx.mem.uploads += 1;
    if (b.host_visible) {
        std::memcpy(b.mapped, data, bytes);
        return;
    }
    Buf staging = make_buffer(ctx, bytes, MemMode::Host,
                              VK_BUFFER_USAGE_TRANSFER_SRC_BIT);
    std::memcpy(staging.mapped, data, bytes);
    copy_and_wait(ctx, staging.buffer, b.buffer, bytes);
    destroy_buffer(ctx, staging);
}

void readback(const Ctx & ctx, Buf & b, void * out, size_t bytes) {
    if (bytes > b.bytes) die("readback-overrun");
    ctx.mem.readback_bytes += bytes;
    ctx.mem.readbacks += 1;
    if (b.host_visible) {
        std::memcpy(out, b.mapped, bytes);
        return;
    }
    Buf staging = make_buffer(ctx, bytes, MemMode::Host,
                              VK_BUFFER_USAGE_TRANSFER_DST_BIT);
    copy_and_wait(ctx, b.buffer, staging.buffer, bytes);
    std::memcpy(out, staging.mapped, bytes);
    destroy_buffer(ctx, staging);
}

struct Pipe {
    VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    VkPipeline pipeline = VK_NULL_HANDLE;
    VkDescriptorPool pool = VK_NULL_HANDLE;
    VkDescriptorSet set = VK_NULL_HANDLE;
    std::vector<VkDescriptorType> bindings;
    uint32_t push_size = 0;
};

Pipe make_pipe(const Ctx & ctx, const unsigned char * spv, size_t spv_len,
               std::vector<VkDescriptorType> bindings, uint32_t push_size) {
    Pipe p;
    p.bindings = bindings;
    p.push_size = push_size;
    std::vector<VkDescriptorSetLayoutBinding> lb(bindings.size());
    for (size_t i = 0; i < bindings.size(); ++i) {
        lb[i].binding = static_cast<uint32_t>(i);
        lb[i].descriptorType = bindings[i];
        lb[i].descriptorCount = 1;
        lb[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    }
    VkDescriptorSetLayoutCreateInfo dslci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    dslci.bindingCount = static_cast<uint32_t>(lb.size());
    dslci.pBindings = lb.data();
    if (vkCreateDescriptorSetLayout(ctx.device, &dslci, nullptr, &p.dsl) != VK_SUCCESS) {
        die("vk-dsl");
    }
    VkPushConstantRange pcr{};
    pcr.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    pcr.size = push_size;
    VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    plci.setLayoutCount = 1;
    plci.pSetLayouts = &p.dsl;
    if (push_size > 0) {
        plci.pushConstantRangeCount = 1;
        plci.pPushConstantRanges = &pcr;
    }
    if (vkCreatePipelineLayout(ctx.device, &plci, nullptr, &p.layout) != VK_SUCCESS) {
        die("vk-pipeline-layout");
    }
    VkShaderModuleCreateInfo smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    smci.codeSize = spv_len;
    smci.pCode = reinterpret_cast<const uint32_t *>(spv);
    VkShaderModule module = VK_NULL_HANDLE;
    if (vkCreateShaderModule(ctx.device, &smci, nullptr, &module) != VK_SUCCESS) {
        die("vk-shader-module");
    }
    VkComputePipelineCreateInfo cpci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    cpci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    cpci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    cpci.stage.module = module;
    cpci.stage.pName = "main";
    cpci.layout = p.layout;
    if (vkCreateComputePipelines(ctx.device, VK_NULL_HANDLE, 1, &cpci, nullptr,
                                &p.pipeline) != VK_SUCCESS) {
        die("vk-compute-pipeline");
    }
    vkDestroyShaderModule(ctx.device, module, nullptr);

    VkDescriptorPoolSize ps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                            static_cast<uint32_t>(bindings.size())};
    VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    dpci.maxSets = 1;
    dpci.poolSizeCount = 1;
    dpci.pPoolSizes = &ps;
    if (vkCreateDescriptorPool(ctx.device, &dpci, nullptr, &p.pool) != VK_SUCCESS) {
        die("vk-descriptor-pool");
    }
    VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    dsai.descriptorPool = p.pool;
    dsai.descriptorSetCount = 1;
    dsai.pSetLayouts = &p.dsl;
    if (vkAllocateDescriptorSets(ctx.device, &dsai, &p.set) != VK_SUCCESS) {
        die("vk-descriptor-set");
    }
    return p;
}

void destroy_pipe(const Ctx & ctx, Pipe & p) {
    if (p.pipeline) vkDestroyPipeline(ctx.device, p.pipeline, nullptr);
    if (p.layout) vkDestroyPipelineLayout(ctx.device, p.layout, nullptr);
    if (p.dsl) vkDestroyDescriptorSetLayout(ctx.device, p.dsl, nullptr);
    if (p.pool) vkDestroyDescriptorPool(ctx.device, p.pool, nullptr);
    p = Pipe{};
}

void bind_buffers(const Ctx & ctx, Pipe & p, const std::vector<Buf *> & bufs) {
    if (bufs.size() != p.bindings.size()) die("bind-count");
    std::vector<VkDescriptorBufferInfo> info(bufs.size());
    std::vector<VkWriteDescriptorSet> writes(bufs.size());
    for (size_t i = 0; i < bufs.size(); ++i) {
        info[i].buffer = bufs[i]->buffer;
        info[i].offset = 0;
        info[i].range = VK_WHOLE_SIZE;
        writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[i].dstSet = p.set;
        writes[i].dstBinding = static_cast<uint32_t>(i);
        writes[i].descriptorCount = 1;
        writes[i].descriptorType = p.bindings[i];
        writes[i].pBufferInfo = &info[i];
    }
    vkUpdateDescriptorSets(ctx.device, static_cast<uint32_t>(writes.size()), writes.data(),
                           0, nullptr);
}

struct Step {
    Pipe * pipe = nullptr;
    std::vector<Buf *> bufs;
    const void * push = nullptr;
    uint32_t push_size = 0;
    uint32_t groups = 0;
};

// Runs a sequence of dispatches once, with storage barriers between steps.
// Returns the GPU-time of each step in microseconds (timestamp queries).
std::vector<double> run_steps(const Ctx & ctx, const std::vector<Step> & steps,
                              bool measure) {
    std::vector<double> gpu_us(steps.size(), 0.0);
    VkCommandBufferAllocateInfo cbi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    cbi.commandPool = ctx.cmd_pool;
    cbi.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cbi.commandBufferCount = 1;
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    vkAllocateCommandBuffers(ctx.device, &cbi, &cmd);
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vkBeginCommandBuffer(cmd, &bi);

    VkQueryPool qp = VK_NULL_HANDLE;
    if (measure) {
        VkQueryPoolCreateInfo qci{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
        qci.queryType = VK_QUERY_TYPE_TIMESTAMP;
        qci.queryCount = static_cast<uint32_t>(steps.size() * 2);
        if (vkCreateQueryPool(ctx.device, &qci, nullptr, &qp) != VK_SUCCESS) die("vk-query-pool");
        vkCmdResetQueryPool(cmd, qp, 0, static_cast<uint32_t>(steps.size() * 2));
    }
    for (size_t i = 0; i < steps.size(); ++i) {
        const Step & s = steps[i];
        if (i > 0) {
            VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
            mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
            mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
            vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                 VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0,
                                 nullptr, 0, nullptr);
        }
        bind_buffers(ctx, *s.pipe, s.bufs);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, s.pipe->pipeline);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, s.pipe->layout, 0, 1,
                                &s.pipe->set, 0, nullptr);
        if (s.push_size) {
            vkCmdPushConstants(cmd, s.pipe->layout, VK_SHADER_STAGE_COMPUTE_BIT, 0,
                               s.push_size, s.push);
        }
        if (measure) {
            vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, qp,
                                static_cast<uint32_t>(i * 2));
        }
        vkCmdDispatch(cmd, s.groups, 1, 1);
        if (measure) {
            vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, qp,
                                static_cast<uint32_t>(i * 2 + 1));
        }
    }
    vkEndCommandBuffer(cmd);
    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    si.commandBufferCount = 1;
    si.pCommandBuffers = &cmd;
    VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    VkFence fence = VK_NULL_HANDLE;
    vkCreateFence(ctx.device, &fci, nullptr, &fence);
    if (vkQueueSubmit(ctx.queue, 1, &si, fence) != VK_SUCCESS) die("vk-submit");
    if (vkWaitForFences(ctx.device, 1, &fence, VK_TRUE, UINT64_MAX) != VK_SUCCESS) {
        die("vk-fence");
    }
    if (measure) {
        std::vector<uint64_t> ts(steps.size() * 2);
        if (vkGetQueryPoolResults(ctx.device, qp, 0, static_cast<uint32_t>(ts.size()),
                                  ts.size() * sizeof(uint64_t), ts.data(),
                                  sizeof(uint64_t), VK_QUERY_RESULT_64_BIT |
                                  VK_QUERY_RESULT_WAIT_BIT) != VK_SUCCESS) {
            die("vk-query-results");
        }
        const double period = ctx.info.timestamp_period_ns;
        for (size_t i = 0; i < steps.size(); ++i) {
            const uint64_t a = ts[i * 2], b = ts[i * 2 + 1];
            gpu_us[i] = b >= a ? static_cast<double>(b - a) * period / 1000.0 : 0.0;
        }
        vkDestroyQueryPool(ctx.device, qp, nullptr);
    }
    vkDestroyFence(ctx.device, fence, nullptr);
    vkFreeCommandBuffers(ctx.device, ctx.cmd_pool, 1, &cmd);
    return gpu_us;
}

// Benchmarks one dispatch repeated `iters` times in a single submission.
std::vector<double> bench_dispatch(const Ctx & ctx, Step step, uint32_t iters,
                                   double * wall_us_per_iter = nullptr) {
    std::vector<double> gpu_us;
    if (iters == 0) return gpu_us;
    gpu_us.reserve(iters);
    VkCommandBufferAllocateInfo cbi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    cbi.commandPool = ctx.cmd_pool;
    cbi.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cbi.commandBufferCount = 1;
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    vkAllocateCommandBuffers(ctx.device, &cbi, &cmd);
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vkBeginCommandBuffer(cmd, &bi);
    VkQueryPool qp = VK_NULL_HANDLE;
    bool measure = ctx.info.timestamps;
    if (measure) {
        VkQueryPoolCreateInfo qci{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
        qci.queryType = VK_QUERY_TYPE_TIMESTAMP;
        qci.queryCount = iters * 2;
        if (vkCreateQueryPool(ctx.device, &qci, nullptr, &qp) != VK_SUCCESS) die("vk-query-pool");
        vkCmdResetQueryPool(cmd, qp, 0, iters * 2);
    }
    bind_buffers(ctx, *step.pipe, step.bufs);
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, step.pipe->pipeline);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, step.pipe->layout, 0, 1,
                            &step.pipe->set, 0, nullptr);
    if (step.push_size) {
        vkCmdPushConstants(cmd, step.pipe->layout, VK_SHADER_STAGE_COMPUTE_BIT, 0,
                           step.push_size, step.push);
    }
    for (uint32_t it = 0; it < iters; ++it) {
        if (measure) {
            vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, qp, it * 2);
        }
        vkCmdDispatch(cmd, step.groups, 1, 1);
        if (measure) {
            vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, qp, it * 2 + 1);
        }
    }
    vkEndCommandBuffer(cmd);
    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    si.commandBufferCount = 1;
    si.pCommandBuffers = &cmd;
    VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    VkFence fence = VK_NULL_HANDLE;
    vkCreateFence(ctx.device, &fci, nullptr, &fence);
    const auto t_submit = Clock::now();
    if (vkQueueSubmit(ctx.queue, 1, &si, fence) != VK_SUCCESS) die("vk-submit");
    if (vkWaitForFences(ctx.device, 1, &fence, VK_TRUE, UINT64_MAX) != VK_SUCCESS) {
        die("vk-fence");
    }
    if (wall_us_per_iter) {
        *wall_us_per_iter = us_since(t_submit) / static_cast<double>(iters);
    }
    if (measure) {
        std::vector<uint64_t> ts(iters * 2);
        if (vkGetQueryPoolResults(ctx.device, qp, 0, iters * 2, ts.size() * sizeof(uint64_t),
                                  ts.data(), sizeof(uint64_t),
                                  VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT) !=
            VK_SUCCESS) {
            die("vk-query-results");
        }
        const double period = ctx.info.timestamp_period_ns;
        for (uint32_t it = 0; it < iters; ++it) {
            const uint64_t a = ts[it * 2], b = ts[it * 2 + 1];
            gpu_us.push_back(b >= a ? static_cast<double>(b - a) * period / 1000.0 : 0.0);
        }
        vkDestroyQueryPool(ctx.device, qp, nullptr);
    }
    vkDestroyFence(ctx.device, fence, nullptr);
    vkFreeCommandBuffers(ctx.device, ctx.cmd_pool, 1, &cmd);
    return gpu_us;
}

// -----------------------------------------------------------------------------
// Encoded case
// -----------------------------------------------------------------------------

struct EncodedCase {
    std::string fixture;
    std::string slice;   // K | V
    std::string config;
    uint32_t tokens = 0;
    uint32_t dim = 0;
    uint32_t heads = 1;
    std::vector<uint8_t> wire;
    std::vector<float> cpu_decode; // ptq_decode output (empty on failure)
    std::string encode_status;
    ptq::PtqStats stats;
};

struct ConfigSpec {
    std::string name;
    int kind;
};

const std::vector<ConfigSpec> & config_specs() {
    static const std::vector<ConfigSpec> specs = {
        {"ptq-4b-polar-sym", 0},
        {"ptq-8b-polar-sym", 1},
        {"ptq-3b-polar-sym", 2},
        {"ptq-turbo-3p2", 3},
        {"ptq-4b-hadamard-asym", 4},
        {"ptq-adaptive-5pct", 5},
        {"ptq-4b-identity", 6},
        {"ptq-4b-blockpolar", 7},
        {"ptq-4b-polar-bs16", 8},
    };
    return specs;
}

uint32_t cfg_block(uint32_t dim) {
    if (dim >= 32) return 32;
    return std::max<uint32_t>(8, dim);
}

ptq::PtqConfig make_config(int kind, uint32_t dim) {
    ptq::PtqConfig c;
    c.dim = dim;
    c.heads = 1;
    c.block_size = cfg_block(dim);
    c.rotation = ptq::PtqRotation::Polar;
    c.adaptive = false;
    c.bits = 4;
    c.residual_bits = 0;
    c.enforce_error_budget = false;
    switch (kind) {
        case 1: c.bits = 8; break;
        case 2: c.bits = 3; break;
        case 3: c.bits = 3; c.residual_bits = 2; break;
        case 4:
            c.rotation = ptq::PtqRotation::Hadamard;
            c.mode = ptq::PtqQuantMode::Asymmetric;
            c.bits = 4;
            break;
        case 5:
            c.adaptive = true;
            c.min_bits = 2;
            c.max_bits = 8;
            c.residual_bits = 3;
            c.max_rel_error = 0.05;
            c.enforce_error_budget = true;
            break;
        case 6: c.rotation = ptq::PtqRotation::Identity; c.bits = 4; break;
        case 7: c.rotation = ptq::PtqRotation::BlockPolar; c.bits = 4; break;
        case 8: c.block_size = std::min<uint32_t>(16, dim); c.bits = 4; break;
        default: break;
    }
    return c;
}

// Encodes one case. Head dims beyond kPtqMaxDim are a typed codec-limit
// NODATA, not a tool failure. Polar is supported at every dim <= kPtqMaxDim:
// above kPtqMaxPolarDim the codec uses its documented bounded block-polar
// construction instead of the full d x d polar factor.
EncodedCase encode_case(const std::string & fixture, const std::string & slice,
                        const std::string & config, const std::vector<float> & data,
                        uint32_t tokens, uint32_t dim, int kind) {
    EncodedCase ec;
    ec.fixture = fixture;
    ec.slice = slice;
    ec.config = config;
    ec.tokens = tokens;
    ec.dim = dim;
    if (dim > ptq::kPtqMaxDim) {
        // Typed codec limit, not a tool failure: the wire format caps a head
        // dimension at kPtqMaxDim.
        ec.encode_status = "NODATA:codec-limit:head-dim:" + std::to_string(dim) +
                           ">" + std::to_string(ptq::kPtqMaxDim);
        return ec;
    }
    const ptq::PtqConfig cfg = make_config(kind, dim);
    const ptq::PtqStatus st = ptq::ptq_encode(data.data(), data.size(), cfg, ec.wire,
                                             &ec.stats);
    if (st != ptq::PtqStatus::Ok) {
        ec.encode_status = ptq::ptq_status_reason(st);
        return ec;
    }
    ec.encode_status = "OK";
    if (ptq::ptq_decode(ec.wire.data(), ec.wire.size(), ec.cpu_decode) != ptq::PtqStatus::Ok) {
        ec.cpu_decode.clear();
        ec.encode_status = "RED:cpu-decode-failed";
    }
    return ec;
}

// -----------------------------------------------------------------------------
// GPU decode of one wire
// -----------------------------------------------------------------------------

struct GpuRun {
    std::string status = "NODATA:not-run";
    std::vector<float> rotated;
    std::vector<float> full;
    std::vector<float> scores;
    bool gpu_flag_nonfinite = false;
    double gpu_us_dequant = 0.0;
    double gpu_us_rotate = 0.0;
    double gpu_us_attention = 0.0;
};

// The rotate kernel variant under test: baseline naive, or the shared-memory
// tiled shader with a given local size, row tile and staging flag.
struct RotVariant {
    Pipe * pipe = nullptr;
    uint32_t local_size = 64;
    uint32_t rows_per_group = 4;
    uint32_t tile = 64; // 0 = direct Y reads, 64 = shared staging
    const char * name = "baseline";
};

constexpr uint32_t kRotVariants = 6;
struct RotVariantDesc {
    const char * name;
    uint32_t local_size;
    uint32_t rows_per_group;
};

struct Kernels {
    Pipe dequant;
    Pipe rotate;         // baseline naive
    Pipe rotate_tiled[kRotVariants];
    Pipe attention;
    RotVariant best_rotate;
};

struct RotateTiledPush {
    uint32_t dim, heads, row_width, rows, tile;
};

struct DequantPush {
    uint32_t block_size, elements, blocks;
};

struct RotateNaivePush {
    uint32_t dim, heads, total;
};

GpuRun gpu_decode(const Ctx & ctx, Kernels & k, const std::vector<uint8_t> & wire,
                  const WireInfo & wi, MemMode mode, const RotVariant & rv) {
    GpuRun r;
    ptq::PtqSpans spans;
    if (ptq::ptq_wire_spans(wire.data(), wire.size(), spans) != ptq::PtqStatus::Ok) {
        r.status = "RED:spans";
        return r;
    }
    // Rotation matrices (read-only CPU builder).
    const ptq::PtqRotation rot = static_cast<ptq::PtqRotation>(wi.rotation_mode);
    std::vector<float> rotations;
    rotations.reserve(static_cast<size_t>(wi.heads) * wi.dim * wi.dim);
    for (uint32_t h = 0; h < wi.heads; ++h) {
        std::vector<float> R;
        if (!ptq::ptq_make_rotation(wi.dim, wi.seed, wi.layer, wi.head + h, rot, R)) {
            r.status = "RED:rotation-build";
            return r;
        }
        rotations.insert(rotations.end(), R.begin(), R.end());
    }

    std::vector<uint32_t> meta_off(wi.blocks), code_off(wi.blocks);
    for (uint32_t i = 0; i < wi.blocks; ++i) {
        meta_off[i] = wi.table[i].meta_off;
        code_off[i] = wi.table[i].code_off;
    }
    const size_t wire_words = (wire.size() + 3) / 4;
    std::vector<uint32_t> wire_u32(wire_words, 0);
    std::memcpy(wire_u32.data(), wire.data(), wire.size());

    Buf b_wire = make_buffer(ctx, wire_words * 4, mode);
    Buf b_meta = make_buffer(ctx, meta_off.size() * 4, mode);
    Buf b_code = make_buffer(ctx, code_off.size() * 4, mode);
    Buf b_rot = make_buffer(ctx, static_cast<size_t>(wi.elements) * 4, mode);
    Buf b_out = make_buffer(ctx, static_cast<size_t>(wi.elements) * 4, mode);
    Buf b_flags = make_buffer(ctx, 64, mode);
    Buf b_R = make_buffer(ctx, std::max<size_t>(rotations.size(), 1) * 4, mode);
    upload(ctx, b_wire, wire_u32.data(), wire_u32.size() * 4);
    upload(ctx, b_meta, meta_off.data(), meta_off.size() * 4);
    upload(ctx, b_code, code_off.data(), code_off.size() * 4);
    upload(ctx, b_R, rotations.data(), rotations.size() * 4);
    uint32_t zero_flags[16] = {0};
    upload(ctx, b_flags, zero_flags, sizeof(zero_flags));

    DequantPush dp;
    dp.block_size = wi.block_size;
    dp.elements = wi.elements;
    dp.blocks = wi.blocks;

    Step sd;
    sd.pipe = &k.dequant;
    sd.bufs = {&b_wire, &b_meta, &b_code, &b_rot, &b_flags};
    sd.push = &dp;
    sd.push_size = sizeof(dp);
    sd.groups = (wi.blocks + 63) / 64;
    Step sr;
    RotateTiledPush rtp{wi.dim, wi.heads, wi.dim * wi.heads, wi.rows, rv.tile};
    RotateNaivePush rp;
    rp.dim = wi.dim;
    rp.heads = wi.heads;
    rp.total = wi.rows * wi.heads * wi.dim;
    sr.pipe = rv.pipe;
    sr.bufs = {&b_R, &b_rot, &b_out, &b_flags};
    if (rv.rows_per_group == 0) { // baseline naive shader
        sr.push = &rp;
        sr.push_size = sizeof(rp);
        sr.groups = (rp.total + 63) / 64;
    } else {
        sr.push = &rtp;
        sr.push_size = sizeof(rtp);
        sr.groups = ((wi.rows + rv.rows_per_group - 1) / rv.rows_per_group) * wi.heads;
    }
    const std::vector<double> times = run_steps(ctx, {sd, sr}, true);
    r.gpu_us_dequant = times[0];
    r.gpu_us_rotate = times[1];

    r.rotated.resize(wi.elements);
    readback(ctx, b_rot, r.rotated.data(), static_cast<size_t>(wi.elements) * 4);
    r.full.resize(wi.elements);
    readback(ctx, b_out, r.full.data(), static_cast<size_t>(wi.elements) * 4);
    uint32_t fl[16] = {0};
    readback(ctx, b_flags, fl, sizeof(fl));
    r.gpu_flag_nonfinite = (fl[0] & 1u) != 0u;
    r.status = r.gpu_flag_nonfinite ? "RED:gpu-nonfinite" : "OK";

    destroy_buffer(ctx, b_wire);
    destroy_buffer(ctx, b_meta);
    destroy_buffer(ctx, b_code);
    destroy_buffer(ctx, b_rot);
    destroy_buffer(ctx, b_out);
    destroy_buffer(ctx, b_flags);
    destroy_buffer(ctx, b_R);
    return r;
}

// Attention proxy on the full (inverse-rotated) key matrix of one head.
GpuRun gpu_attention(const Ctx & ctx, Kernels & k, const std::vector<float> & K,
                     uint32_t tokens, uint32_t dim, MemMode mode) {
    GpuRun r;
    const size_t n = static_cast<size_t>(tokens) * tokens;
    Buf b_k = make_buffer(ctx, K.size() * 4, mode);
    Buf b_s = make_buffer(ctx, n * 4, mode);
    Buf b_flags = make_buffer(ctx, 64, mode);
    upload(ctx, b_k, K.data(), K.size() * 4);
    uint32_t zero_flags[16] = {0};
    upload(ctx, b_flags, zero_flags, sizeof(zero_flags));
    struct Push { uint32_t tokens, dim; float inv; } p;
    p.tokens = tokens;
    p.dim = dim;
    p.inv = 1.0f / std::sqrt(static_cast<float>(dim));
    Step s;
    s.pipe = &k.attention;
    s.bufs = {&b_k, &b_s, &b_flags};
    s.push = &p;
    s.push_size = sizeof(p);
    s.groups = static_cast<uint32_t>((n + 63) / 64);
    const std::vector<double> times = run_steps(ctx, {s}, true);
    r.gpu_us_attention = times[0];
    r.scores.resize(n);
    readback(ctx, b_s, r.scores.data(), n * 4);
    uint32_t fl[16] = {0};
    readback(ctx, b_flags, fl, sizeof(fl));
    r.gpu_flag_nonfinite = (fl[0] & 1u) != 0u;
    r.status = r.gpu_flag_nonfinite ? "RED:gpu-nonfinite" : "OK";
    destroy_buffer(ctx, b_k);
    destroy_buffer(ctx, b_s);
    destroy_buffer(ctx, b_flags);
    return r;
}

// -----------------------------------------------------------------------------
// Receipt helpers: reseal a tampered wire so integrity checks pass but payload
// validation must catch it.
// -----------------------------------------------------------------------------

void reseal_wire(std::vector<uint8_t> & wire) {
    uint8_t * h = wire.data();
    std::memset(h + ptq::kPtqOffsetChecksum, 0, 8);
    std::memset(h + ptq::kPtqOffsetSha256, 0, 32);
    // Both fields are zeroed for both hashes: FNV-1a 64 over the header then
    // the payload, and SHA-256 over the same bytes.
    uint64_t fnv = ptq::ptq_fnv1a64(h, ptq::kPtqHeaderBytes);
    const uint64_t prime = 1099511628211ULL;
    for (size_t i = ptq::kPtqHeaderBytes; i < wire.size(); ++i) {
        fnv ^= static_cast<uint64_t>(wire[i]);
        fnv *= prime;
    }
    uint8_t digest[32];
    ptq::ptq_sha256(wire.data(), wire.size(), digest);
    std::memcpy(h + ptq::kPtqOffsetSha256, digest, 32);
    for (int i = 0; i < 8; ++i) {
        h[ptq::kPtqOffsetChecksum + i] = static_cast<uint8_t>((fnv >> (8 * i)) & 0xFF);
    }
}

// -----------------------------------------------------------------------------
// Main
// -----------------------------------------------------------------------------

struct Options {
    std::vector<std::string> extracts;
    std::string json_path;
    std::string device;
    uint32_t max_pairs = 0; // 0 = every pair of every unique bundle
    uint32_t bench_iters = 30;
    uint32_t perf_rounds = 5;
    double wait_quiet_s = 0.0; // bounded wait for a quieter host (0 = no wait)
    double quiet_load = 4.0;
    bool quick = false;
    bool bench = true;
};

} // namespace

int main(int argc, char ** argv) {
    Options opt;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--extract" && i + 1 < argc) opt.extracts.push_back(argv[++i]);
        else if (a == "--json" && i + 1 < argc) opt.json_path = argv[++i];
        else if (a == "--device" && i + 1 < argc) opt.device = argv[++i];
        else if (a == "--max-pairs" && i + 1 < argc) opt.max_pairs = static_cast<uint32_t>(std::max(0, std::atoi(argv[++i])));
        else if (a == "--bench-iters" && i + 1 < argc) opt.bench_iters = static_cast<uint32_t>(std::max(1, std::atoi(argv[++i])));
        else if (a == "--perf-rounds" && i + 1 < argc) opt.perf_rounds = static_cast<uint32_t>(std::max(1, std::atoi(argv[++i])));
        else if (a == "--wait-quiet" && i + 1 < argc) opt.wait_quiet_s = std::max(0.0, std::atof(argv[++i]));
        else if (a == "--quiet-load" && i + 1 < argc) opt.quiet_load = std::max(0.1, std::atof(argv[++i]));
        else if (a == "--quick") opt.quick = true;
        else if (a == "--no-bench") opt.bench = false;
        else if (a == "-h" || a == "--help") {
            std::printf(
                "usage: kv_polar_gpu [--extract KVEX.bin]... [--json OUT.json]\n"
                "                    [--device NAME] [--max-pairs N (0=all)]\n"
                "                    [--bench-iters N] [--perf-rounds N]\n"
                "                    [--wait-quiet SECONDS]\n"
                "                    [--quiet-load AVG] [--quick] [--no-bench]\n");
            return 0;
        } else {
            std::fprintf(stderr, "NODATA:unknown-argument:%s\n", a.c_str());
            return 3;
        }
    }

    Ctx ctx;
    ctx.mem_mode = MemMode::Device;
    init_vulkan(ctx, opt.device);
    std::fprintf(stderr, "gpu: %s (%s %s)\n", ctx.info.name.c_str(),
                 ctx.info.driver_name.c_str(), ctx.info.driver_info.c_str());

    // Optional bounded wait for a quieter host; recorded either way.
    struct QuietWait {
        bool requested = false, reached = false;
        double timeout_s = 0.0, threshold = 0.0, waited_s = 0.0;
        double load_before = -1.0, load_after = -1.0;
    } quiet;
    if (opt.wait_quiet_s > 0.0) {
        quiet.requested = true;
        quiet.timeout_s = opt.wait_quiet_s;
        quiet.threshold = opt.quiet_load;
        quiet.waited_s = wait_for_quiet(opt.wait_quiet_s, opt.quiet_load,
                                        quiet.load_before, quiet.load_after,
                                        quiet.reached);
        std::fprintf(stderr, "quiet-wait: %.0fs waited, load %.2f -> %.2f, reached=%s\n",
                     quiet.waited_s, quiet.load_before, quiet.load_after,
                     quiet.reached ? "yes" : "NODATA:timeout");
    }
    const double run_load_start = read_loadavg1();
    const std::string run_clock_start = read_gpu_clock();

    Kernels kernels;
    kernels.dequant = make_pipe(ctx, ptq_dequant_comp_spv, ptq_dequant_comp_spv_len,
                                {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                                 VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                                 VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                                 VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                                 VK_DESCRIPTOR_TYPE_STORAGE_BUFFER},
                                sizeof(uint32_t) * 3);
    kernels.rotate = make_pipe(ctx, ptq_rotate_comp_spv, ptq_rotate_comp_spv_len,
                               {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                                VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                                VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                                VK_DESCRIPTOR_TYPE_STORAGE_BUFFER},
                               sizeof(uint32_t) * 3);
    const unsigned char * tiled_spv[kRotVariants] = {
        ptq_rotate_tiled_64_1_comp_spv, ptq_rotate_tiled_64_4_comp_spv,
        ptq_rotate_tiled_64_8_comp_spv, ptq_rotate_tiled_128_1_comp_spv,
        ptq_rotate_tiled_128_4_comp_spv, ptq_rotate_tiled_128_8_comp_spv};
    const unsigned int tiled_len[kRotVariants] = {
        ptq_rotate_tiled_64_1_comp_spv_len, ptq_rotate_tiled_64_4_comp_spv_len,
        ptq_rotate_tiled_64_8_comp_spv_len, ptq_rotate_tiled_128_1_comp_spv_len,
        ptq_rotate_tiled_128_4_comp_spv_len, ptq_rotate_tiled_128_8_comp_spv_len};
    for (uint32_t i = 0; i < kRotVariants; ++i) {
        kernels.rotate_tiled[i] = make_pipe(
            ctx, tiled_spv[i], tiled_len[i],
            {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
             VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER},
            sizeof(RotateTiledPush));
    }
    kernels.attention = make_pipe(ctx, ptq_attention_comp_spv, ptq_attention_comp_spv_len,
                                  {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                                   VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                                   VK_DESCRIPTOR_TYPE_STORAGE_BUFFER},
                                  sizeof(uint32_t) * 2 + sizeof(float));
    // Default rotate variant: tiled LS64 M8 with shared staging; the perf
    // section re-tunes it from measurements.
    kernels.best_rotate = RotVariant{&kernels.rotate_tiled[2], 64, 8, 64,
                                     "rotate/tiled-ls64/m8/tile64"};

    // ---- Fixtures -----------------------------------------------------------
    // Every unique KVEX bundle is loaded; duplicates are detected by SHA-256
    // and recorded (never silently re-validated under a second name).
    struct SkippedBundle {
        std::string path, sha256, reason, duplicate_of;
    };
    std::vector<SkippedBundle> skipped_bundles;
    std::map<std::string, std::string> seen_sha;
    std::vector<Fixture> fixtures;
    for (const std::string & path : opt.extracts) {
        std::vector<uint8_t> blob;
        if (!read_file(path, blob)) {
            skipped_bundles.push_back({path, "", "NODATA:unreadable", ""});
            std::fprintf(stderr, "NODATA:unreadable-extract:%s\n", path.c_str());
            continue;
        }
        const std::string blob_sha = sha256_hex(blob.data(), blob.size());
        auto dup = seen_sha.find(blob_sha);
        if (dup != seen_sha.end()) {
            skipped_bundles.push_back({path, blob_sha, "duplicate-sha256", dup->second});
            std::fprintf(stderr, "NODATA:duplicate-bundle:%s==%s\n", path.c_str(),
                         dup->second.c_str());
            continue;
        }
        Fixture fx;
        fx.name = "captured:" + path;
        fx.kind = "OBSERVED-CAPTURED";
        fx.source = path;
        fx.file_bytes = blob.size();
        fx.sha256 = blob_sha;
        std::string err;
        if (!parse_kvex(blob, fx, err)) {
            skipped_bundles.push_back({path, blob_sha, "NODATA:parse:" + err, ""});
            std::fprintf(stderr, "NODATA:extract-parse:%s:%s\n", path.c_str(), err.c_str());
            continue;
        }
        seen_sha[blob_sha] = path;
        fx.pairs_total = static_cast<uint32_t>(fx.pairs.size());
        if (opt.max_pairs > 0 && fx.pairs.size() > opt.max_pairs) {
            fx.pairs.resize(opt.max_pairs);
        }
        fixtures.push_back(std::move(fx));
    }
    if (!opt.quick) {
        fixtures.push_back(make_synthetic("synthetic-gauss", 0, 32, 64, 2));
        fixtures.push_back(make_synthetic("synthetic-heavy", 1, 32, 64, 2));
        fixtures.push_back(make_synthetic("synthetic-outlier", 2, 32, 64, 2));
        fixtures.push_back(make_synthetic("synthetic-lowrank", 3, 32, 64, 2));
        for (uint32_t d : {8u, 16u, 32u, 128u}) {
            fixtures.push_back(make_synthetic("synthetic-dim" + std::to_string(d), 0,
                                              40, d, 1));
        }
    }
    if (opt.quick && fixtures.empty()) {
        fixtures.push_back(make_synthetic("synthetic-gauss", 0, 8, 64, 1));
    }

    // ---- Validation ---------------------------------------------------------
    std::vector<EncodedCase> cases;
    for (const Fixture & fx : fixtures) {
        for (const KvPair & p : fx.pairs) {
            for (int which = 0; which < 2; ++which) {
                const std::vector<float> & data = which == 0 ? p.K : p.V;
                const std::string slice = which == 0 ? "K" : "V";
                for (const ConfigSpec & cs : config_specs()) {
                    if (opt.quick && cs.kind > 3) continue;
                    cases.push_back(encode_case(fx.name, slice, cs.name, data, p.tokens,
                                                p.dim, cs.kind));
                }
            }
        }
    }

    struct Row {
        std::string fixture, slice, config, status;
        uint32_t tokens = 0, dim = 0, blocks = 0, elements = 0;
        uint32_t bits_min = 0, bits_max = 0, raw_blocks = 0, residual_blocks = 0;
        uint32_t rotation_mode = 0;
        uint64_t wire_bytes = 0;
        Diff dequant_vs_cpu;   // rotated domain, GPU vs CPU replica
        Diff full_vs_cpu;      // final f32, GPU vs ptq_decode
        Diff full_vs_f32twin;  // final f32, GPU vs CPU f32-accumulation twin
        bool gpu_nonfinite = false;
        double gpu_us_dequant = 0.0, gpu_us_rotate = 0.0;
    };
    std::vector<Row> rows;
    uint32_t ok_rows = 0, red_rows = 0, nodata_rows = 0;
    uint32_t dequant_exact_rows = 0;
    uint64_t dequant_compared = 0, dequant_mismatched = 0;
    uint64_t full_compared = 0;
    double worst_full_rel = 0.0;
    double worst_full_rel_fro = 0.0;
    uint64_t worst_full_ulp = 0;
    // Deterministic corpus hash over every wire actually exercised (name +
    // length + bytes), so the receipt binds the exact wire inputs.
    std::vector<uint8_t> wire_corpus;

    struct CrossModeCheck {
        std::string fixture, config;
        uint32_t dim = 0, tokens = 0;
        bool dequant_bit_exact = false, rotate_bit_exact = false;
        std::string status;
    };
    std::vector<CrossModeCheck> cross_checks;
    std::map<std::string, bool> cross_done;
    uint32_t dim_limit_rows = 0;

    for (const EncodedCase & ec : cases) {
        if (!ec.wire.empty()) {
            const std::string id = ec.fixture + "|" + ec.slice + "|" + ec.config + "|";
            wire_corpus.insert(wire_corpus.end(), id.begin(), id.end());
            const uint32_t n = static_cast<uint32_t>(ec.wire.size());
            for (int b = 0; b < 4; ++b) wire_corpus.push_back(static_cast<uint8_t>((n >> (8 * b)) & 0xFF));
            wire_corpus.insert(wire_corpus.end(), ec.wire.begin(), ec.wire.end());
        }
        Row row;
        row.fixture = ec.fixture;
        row.slice = ec.slice;
        row.config = ec.config;
        row.tokens = ec.tokens;
        row.dim = ec.dim;
        row.status = ec.encode_status;
        if (!ec.wire.empty()) {
            WireInfo wi;
            const std::string ws = build_wire_info(ec.wire, wi);
            if (ws != "OK") {
                row.status = ws;
            } else {
                row.blocks = wi.blocks;
                row.elements = wi.elements;
                row.bits_min = wi.bits_min;
                row.bits_max = wi.bits_max;
                row.raw_blocks = wi.raw_blocks;
                row.residual_blocks = wi.residual_blocks;
                row.rotation_mode = wi.rotation_mode;
                row.wire_bytes = wi.wire_bytes;
                GpuRun g = gpu_decode(ctx, kernels, ec.wire, wi, MemMode::Device,
                                      kernels.best_rotate);
                row.gpu_nonfinite = g.gpu_flag_nonfinite;
                row.gpu_us_dequant = g.gpu_us_dequant;
                row.gpu_us_rotate = g.gpu_us_rotate;
                if (g.status != "OK") {
                    row.status = g.status;
                } else {
                    std::vector<float> cpu_rot;
                    cpu_dequant_rotated(ec.wire, wi, cpu_rot);
                    row.dequant_vs_cpu = compare(g.rotated, cpu_rot);
                    // CPU f32-accumulation twin of the inverse rotation.
                    std::vector<float> twin(wi.elements, 0.0f);
                    std::vector<float> R;
                    const ptq::PtqRotation rot = static_cast<ptq::PtqRotation>(wi.rotation_mode);
                    const uint64_t row_width = static_cast<uint64_t>(wi.dim) * wi.heads;
                    for (uint32_t h = 0; h < wi.heads; ++h) {
                        if (!ptq::ptq_make_rotation(wi.dim, wi.seed, wi.layer, wi.head + h,
                                                   rot, R)) {
                            R.clear();
                            break;
                        }
                        for (uint32_t r = 0; r < wi.rows; ++r) {
                            const size_t off = static_cast<size_t>(r) * row_width +
                                              static_cast<size_t>(h) * wi.dim;
                            cpu_rotate_inverse_f32(R, g.rotated.data() + off,
                                                   twin.data() + off, wi.dim);
                        }
                    }
                    row.full_vs_f32twin = compare(g.full, twin);

                    // Device-local vs host-visible must be bit-identical:
                    // memory placement may not change a single bit. One
                    // (fixture, dim) probe each, capped.
                    bool cross_red = false;
                    const std::string ck = ec.fixture + "|" + std::to_string(wi.dim);
                    if (cross_done.find(ck) == cross_done.end() && cross_checks.size() < 32) {
                        cross_done[ck] = true;
                        GpuRun gh = gpu_decode(ctx, kernels, ec.wire, wi, MemMode::Host,
                                               kernels.best_rotate);
                        CrossModeCheck cc;
                        cc.fixture = ec.fixture;
                        cc.config = ec.config;
                        cc.dim = wi.dim;
                        cc.tokens = wi.rows;
                        if (gh.status == "OK" && gh.rotated.size() == g.rotated.size() &&
                            gh.full.size() == g.full.size()) {
                            cc.dequant_bit_exact =
                                std::memcmp(gh.rotated.data(), g.rotated.data(),
                                            g.rotated.size() * sizeof(float)) == 0;
                            cc.rotate_bit_exact =
                                std::memcmp(gh.full.data(), g.full.data(),
                                            g.full.size() * sizeof(float)) == 0;
                            cc.status = (cc.dequant_bit_exact && cc.rotate_bit_exact)
                                            ? "OK" : "RED:cross-mode-mismatch";
                        } else {
                            cc.status = gh.status == "OK" ? "RED:cross-mode-size" : gh.status;
                        }
                        cross_checks.push_back(cc);
                        cross_red = cc.status != "OK";
                    }

                    dequant_compared += row.dequant_vs_cpu.n;
                    dequant_mismatched += row.dequant_vs_cpu.mismatches;
                    if (row.dequant_vs_cpu.mismatches == 0) ++dequant_exact_rows;
                    if (ec.cpu_decode.size() != g.full.size()) {
                        // A size mismatch used to fall through as "OK" because
                        // the empty comparison has cosine 1. Gate it.
                        row.full_vs_cpu = compare(g.full, {});
                        row.status = "RED:decode-size-mismatch";
                    } else {
                        row.full_vs_cpu = compare(g.full, ec.cpu_decode);
                        full_compared += row.full_vs_cpu.n;
                        worst_full_rel = std::max(worst_full_rel, row.full_vs_cpu.max_rel);
                        worst_full_rel_fro =
                            std::max(worst_full_rel_fro, row.full_vs_cpu.rel_fro);
                        worst_full_ulp = std::max(worst_full_ulp, row.full_vs_cpu.max_ulp);
                        // Acceptance: dequant must be bit-exact, the rotate
                        // kernel must be bit-exact against the f32 twin, and
                        // the f64-accumulating CPU decoder may differ only by
                        // f32 rounding (Frobenius-relative + cosine gate;
                        // per-element max_rel is dominated by near-zero
                        // cancellation and is reported, not gated).
                        if (row.dequant_vs_cpu.mismatches != 0) {
                            row.status = "RED:dequant-mismatch";
                        } else if (row.full_vs_f32twin.mismatches != 0) {
                            row.status = "RED:rotate-vs-f32twin";
                        } else if (cross_red) {
                            row.status = "RED:cross-mode-mismatch";
                        } else if (row.full_vs_cpu.nonfinite ||
                                   row.full_vs_cpu.rel_fro > 1e-5 ||
                                   row.full_vs_cpu.cosine < 0.99999) {
                            row.status = "RED:gpu-vs-cpu";
                        } else {
                            row.status = "OK";
                        }
                    }
                }
            }
        }
        if (row.status == "OK") ++ok_rows;
        else if (row.status.rfind("RED", 0) == 0) ++red_rows;
        else {
            ++nodata_rows;
            if (row.status.find("codec-limit") != std::string::npos) ++dim_limit_rows;
        }
        rows.push_back(std::move(row));
    }
    const MemStats mem_validation = ctx.mem;

    // ---- Guards -------------------------------------------------------------
    struct Guard {
        std::string name, expected, observed, status;
    };
    std::vector<Guard> guards;
    auto add_guard = [&](const std::string & name, const std::string & expected,
                        const std::string & observed) {
        Guard g;
        g.name = name;
        g.expected = expected;
        g.observed = observed;
        g.status = (observed == expected) ? "OK" : "RED:unexpected";
        guards.push_back(g);
    };
    {
        // A clean 8-bit polar wire as the guard base.
        std::vector<float> data(64 * 16);
        for (size_t i = 0; i < data.size(); ++i) data[i] = static_cast<float>(next_gauss());
        ptq::PtqConfig c;
        c.dim = 64;
        c.block_size = 32;
        c.rotation = ptq::PtqRotation::Polar;
        c.adaptive = false;
        c.bits = 8;
        c.enforce_error_budget = false;
        c.allow_raw_fallback = false;
        std::vector<uint8_t> base;
        if (ptq::ptq_encode(data.data(), data.size(), c, base) == ptq::PtqStatus::Ok) {
            WireInfo wi;
            build_wire_info(base, wi);
            {
                std::vector<uint8_t> t(base.begin(), base.end() - 1);
                WireInfo w2;
                const std::string s = build_wire_info(t, w2);
                add_guard("truncated-wire", "RED:truncated-wire", s);
            }
            {
                std::vector<uint8_t> t = base;
                t[wi.code_offset + 3] ^= 0x01;
                WireInfo w2;
                const std::string s = build_wire_info(t, w2);
                add_guard("code-byte-flip", "RED:checksum-mismatch", s);
            }
            {
                std::vector<uint8_t> t = base;
                t[wi.code_offset + 3] ^= 0x01;
                // recompute only the FNV checksum, leave SHA-256 stale
                uint8_t * h = t.data();
                std::memset(h + ptq::kPtqOffsetChecksum, 0, 8);
                std::memset(h + ptq::kPtqOffsetSha256, 0, 32);
                uint64_t state = ptq::ptq_fnv1a64(h, ptq::kPtqHeaderBytes);
                const uint64_t prime = 1099511628211ULL;
                for (size_t i = ptq::kPtqHeaderBytes; i < t.size(); ++i) {
                    state ^= static_cast<uint64_t>(t[i]);
                    state *= prime;
                }
                for (int i = 0; i < 8; ++i) {
                    h[ptq::kPtqOffsetChecksum + i] =
                        static_cast<uint8_t>((state >> (8 * i)) & 0xFF);
                }
                WireInfo w2;
                const std::string s = build_wire_info(t, w2);
                add_guard("checksum-rewritten-sha-stale", "RED:digest-mismatch", s);
            }
            {
                // Valid envelope, non-finite bf16 scale in block 0 metadata.
                std::vector<uint8_t> t = base;
                const uint32_t m0 = wi.table[0].meta_off + 1; // after tag
                t[m0] = 0x80;
                t[m0 + 1] = 0x7F; // bf16 +inf
                reseal_wire(t);
                WireInfo w2;
                const std::string s = build_wire_info(t, w2);
                add_guard("nonfinite-scale-resealed", "RED:nonfinite-scale1", s);
            }
        } else {
            guards.push_back({"clean-wire-encode", "OK", "NODATA:encode-failed", "NODATA:encode-failed"});
        }
    }
    {
        // Valid envelope, NaN in a raw block: the GPU must flag it.
        std::vector<float> data(64 * 8);
        for (size_t i = 0; i < data.size(); ++i) data[i] = static_cast<float>(next_gauss());
        ptq::PtqConfig c;
        c.dim = 64;
        c.block_size = 32;
        c.rotation = ptq::PtqRotation::Identity;
        c.adaptive = false;
        c.bits = 1;
        c.residual_bits = 0;
        c.max_rel_error = 0.0;
        c.enforce_error_budget = true;
        c.allow_raw_fallback = true;
        std::vector<uint8_t> base;
        if (ptq::ptq_encode(data.data(), data.size(), c, base) == ptq::PtqStatus::Ok) {
            WireInfo wi;
            build_wire_info(base, wi);
            int raw_index = -1;
            for (uint32_t i = 0; i < wi.blocks; ++i) {
                if (wi.table[i].tag == 2) { raw_index = static_cast<int>(i); break; }
            }
            if (raw_index >= 0) {
                std::vector<uint8_t> t = base;
                const uint32_t off = wi.table[raw_index].code_off;
                t[off] = 0xFF;
                t[off + 1] = 0xFF;
                t[off + 2] = 0xFF;
                t[off + 3] = 0x7F; // quiet NaN
                reseal_wire(t);
                WireInfo w2;
                const std::string s = build_wire_info(t, w2);
                std::string gpu_obs = "NODATA:not-run";
                if (s == "OK") {
                    GpuRun g = gpu_decode(ctx, kernels, t, w2, MemMode::Device,
                                          kernels.best_rotate);
                    gpu_obs = g.gpu_flag_nonfinite ? "RED:gpu-nonfinite" : "NODATA:gpu-missed-nan";
                } else {
                    gpu_obs = s;
                }
                add_guard("raw-nan-resealed", "RED:gpu-nonfinite", gpu_obs);
            } else {
                guards.push_back({"raw-nan-resealed", "RED:gpu-nonfinite",
                                  "NODATA:no-raw-block", "NODATA:no-raw-block"});
            }
        } else {
            guards.push_back({"raw-nan-resealed", "RED:gpu-nonfinite",
                              "NODATA:encode-failed", "NODATA:encode-failed"});
        }
    }
    uint32_t guards_ok = 0, guards_red = 0, guards_nodata = 0;
    for (const Guard & g : guards) {
        if (g.status == "OK") ++guards_ok;
        else if (g.status.rfind("RED", 0) == 0) ++guards_red;
        else ++guards_nodata;
    }

    // ---- Attention proxy ----------------------------------------------------
    // Every pair of every unique bundle (tokens <= 512), at its own head dim.
    // Polar runs at every dim: above kPtqMaxPolarDim the codec uses its
    // documented bounded block-polar construction, so no dimension is
    // silently skipped. GPU scores are cross-checked against the host-visible
    // memory path bit-for-bit.
    struct AttnRow {
        std::string fixture;
        uint32_t tokens = 0, dim = 0;
        std::string status;
        std::string config;
        Diff gpu_vs_f32;
        double kl_gpu_vs_ref = 0.0;
        double kl_f32_vs_ref = 0.0;
        double gpu_us = 0.0;
        double cpu_us_f64 = 0.0;
        double cpu_us_f32 = 0.0;
        bool cross_mode_bit_exact = false;
    };
    std::vector<AttnRow> attn_rows;
    uint32_t attn_red = 0;
    {
        for (const Fixture & fx : fixtures) {
            for (const KvPair & p : fx.pairs) {
                if (p.tokens > 512) continue;
                const std::string cfg = "ptq-8b-polar-sym";
                EncodedCase ec = encode_case(fx.name, "K", cfg, p.K, p.tokens,
                                             p.dim, 1);
                if (ec.encode_status != "OK") continue;
                WireInfo wi;
                const std::string ws = build_wire_info(ec.wire, wi);
                if (ws != "OK") continue;
                GpuRun g = gpu_decode(ctx, kernels, ec.wire, wi, MemMode::Device,
                                      kernels.best_rotate);
                if (g.status != "OK") continue;
                AttnRow ar;
                ar.fixture = fx.name;
                ar.config = cfg;
                ar.tokens = p.tokens;
                ar.dim = p.dim;
                // CPU f32 twin scores and f64 reference.
                const float inv = 1.0f / std::sqrt(static_cast<float>(p.dim));
                std::vector<float> s32(static_cast<size_t>(p.tokens) * p.tokens);
                std::vector<double> s64(s32.size());
                auto t0 = Clock::now();
                for (uint32_t i = 0; i < p.tokens; ++i) {
                    for (uint32_t j = 0; j < p.tokens; ++j) {
                        float acc = 0.0f;
                        for (uint32_t kk = 0; kk < p.dim; ++kk) {
                            acc += g.full[static_cast<size_t>(i) * p.dim + kk] *
                                   g.full[static_cast<size_t>(j) * p.dim + kk];
                        }
                        s32[static_cast<size_t>(i) * p.tokens + j] = acc * inv;
                    }
                }
                ar.cpu_us_f32 = us_since(t0);
                t0 = Clock::now();
                for (uint32_t i = 0; i < p.tokens; ++i) {
                    for (uint32_t j = 0; j < p.tokens; ++j) {
                        double acc = 0.0;
                        for (uint32_t kk = 0; kk < p.dim; ++kk) {
                            acc += static_cast<double>(g.full[static_cast<size_t>(i) * p.dim + kk]) *
                                   g.full[static_cast<size_t>(j) * p.dim + kk];
                        }
                        s64[static_cast<size_t>(i) * p.tokens + j] =
                            acc / std::sqrt(static_cast<double>(p.dim));
                    }
                }
                ar.cpu_us_f64 = us_since(t0);
                GpuRun ga = gpu_attention(ctx, kernels, g.full, p.tokens, p.dim,
                                          MemMode::Device);
                ar.gpu_us = ga.gpu_us_attention;
                ar.gpu_vs_f32 = compare(ga.scores, s32);
                GpuRun gh = gpu_attention(ctx, kernels, g.full, p.tokens, p.dim,
                                          MemMode::Host);
                ar.cross_mode_bit_exact =
                    gh.status == "OK" && gh.scores.size() == ga.scores.size() &&
                    std::memcmp(gh.scores.data(), ga.scores.data(),
                                ga.scores.size() * sizeof(float)) == 0;
                auto softmax_kl = [&](const std::vector<double> & ref,
                                     auto get) -> double {
                    double kl = 0.0;
                    std::vector<double> pr(p.tokens), pc(p.tokens);
                    for (uint32_t i = 0; i < p.tokens; ++i) {
                        double mx = -1e300;
                        for (uint32_t j = 0; j < p.tokens; ++j)
                            mx = std::max(mx, ref[static_cast<size_t>(i) * p.tokens + j]);
                        double sr = 0.0;
                        for (uint32_t j = 0; j < p.tokens; ++j) {
                            pr[j] = std::exp(ref[static_cast<size_t>(i) * p.tokens + j] - mx);
                            sr += pr[j];
                        }
                        double mx2 = -1e300;
                        for (uint32_t j = 0; j < p.tokens; ++j)
                            mx2 = std::max(mx2, get(i, j));
                        double sc = 0.0;
                        for (uint32_t j = 0; j < p.tokens; ++j) {
                            pc[j] = std::exp(get(i, j) - mx2);
                            sc += pc[j];
                        }
                        for (uint32_t j = 0; j < p.tokens; ++j) {
                            const double a = pr[j] / sr;
                            const double b = std::max(pc[j] / sc, 1e-300);
                            if (a > 0.0) kl += a * std::log(a / b);
                        }
                    }
                    return kl / p.tokens;
                };
                ar.kl_gpu_vs_ref = softmax_kl(s64, [&](uint32_t i, uint32_t j) {
                    return static_cast<double>(ga.scores[static_cast<size_t>(i) * p.tokens + j]);
                });
                ar.kl_f32_vs_ref = softmax_kl(s64, [&](uint32_t i, uint32_t j) {
                    return static_cast<double>(s32[static_cast<size_t>(i) * p.tokens + j]);
                });
                ar.status = (ga.status != "OK") ? ga.status
                            : (!ar.cross_mode_bit_exact) ? "RED:cross-mode-mismatch"
                            : (ar.gpu_vs_f32.max_rel < 1e-3) ? "OK"
                            : "RED:attention-mismatch";
                if (ar.status.rfind("RED", 0) == 0) ++attn_red;
                attn_rows.push_back(std::move(ar));
            }
        }
    }

    // ---- Performance --------------------------------------------------------
    // Repeated, interleaved GPU/CPU rounds. Every row records the host load
    // regime and GPU clock alongside min/p10/p50/p90/max, so contention is
    // visible instead of averaged away. Nothing here hides load.
    struct PerfRow {
        std::string name, unit, note, status;
        uint32_t iters = 0, rounds = 0;
        Dist gpu, wall, cpu, cpu2;
        std::vector<double> loads;
        std::vector<std::string> clocks;
        bool derived = false;
    };
    std::vector<PerfRow> perf;
    struct RotTuneRow {
        std::string variant;
        uint32_t local_size = 0, rows_per_group = 0, tile = 0, variant_index = 0;
        Dist gpu;
        std::string status;
    };
    std::vector<RotTuneRow> rot_tuning;
    struct MemCompareRow {
        std::string kernel;
        Dist host, device;
        double speedup_device_vs_host = 0.0;
        std::string status;
    };
    std::vector<MemCompareRow> mem_compare;
    struct RotVariantCheck {
        std::string baseline, tuned;
        bool dequant_bit_exact = false, rotate_bit_exact = false;
        uint64_t tuned_vs_f32twin_mismatches = 0;
        std::string status = "NODATA:not-run";
    } rot_check;

    auto run_perf = [&](const std::string & name, const std::string & unit,
                        const std::string & note, const Step & step,
                        const std::function<void()> & cpu_fn,
                        const std::function<void()> & cpu_fn2,
                        uint32_t cpu_reps, uint32_t warmup) -> PerfRow {
        PerfRow pr;
        pr.name = name;
        pr.unit = unit;
        pr.note = note;
        pr.iters = opt.bench_iters;
        pr.rounds = opt.perf_rounds;
        std::vector<double> gpu_all, wall_all, cpu_all, cpu2_all;
        (void)bench_dispatch(ctx, step, warmup);
        for (uint32_t rd = 0; rd < opt.perf_rounds; ++rd) {
            pr.loads.push_back(read_loadavg1());
            pr.clocks.push_back(read_gpu_clock());
            double wall = 0.0;
            std::vector<double> s = bench_dispatch(ctx, step, opt.bench_iters, &wall);
            gpu_all.insert(gpu_all.end(), s.begin(), s.end());
            wall_all.push_back(wall);
            if (cpu_fn && cpu_reps > 0) {
                const auto t0 = Clock::now();
                for (uint32_t i = 0; i < cpu_reps; ++i) cpu_fn();
                cpu_all.push_back(us_since(t0) / static_cast<double>(cpu_reps));
            }
            if (cpu_fn2 && cpu_reps > 0) {
                const auto t0 = Clock::now();
                for (uint32_t i = 0; i < cpu_reps; ++i) cpu_fn2();
                cpu2_all.push_back(us_since(t0) / static_cast<double>(cpu_reps));
            }
        }
        pr.gpu = dist_of(gpu_all);
        pr.wall = dist_of(wall_all);
        pr.cpu = dist_of(cpu_all);
        pr.cpu2 = dist_of(cpu2_all);
        pr.status = pr.gpu.n ? "OK" : "NODATA:no-timestamps";
        return pr;
    };

    MemStats mem_dev_buffers, mem_host_buffers, mem_perf;
    if (opt.bench) {
        // A larger synthetic KV tile so launch overhead is not the whole story.
        Fixture big = make_synthetic("perf-big", 0, 4096, 64, 1);
        const KvPair & bp = big.pairs[0];
        EncodedCase ec = encode_case(big.name, "K", "ptq-4b-polar-sym", bp.K,
                                     bp.tokens, bp.dim, 0);
        if (ec.encode_status == "OK") {
            WireInfo wi;
            const std::string ws = build_wire_info(ec.wire, wi);
            if (ws == "OK") {
                const size_t wire_words = (ec.wire.size() + 3) / 4;
                std::vector<uint32_t> wire_u32(wire_words, 0);
                std::memcpy(wire_u32.data(), ec.wire.data(), ec.wire.size());
                std::vector<uint32_t> meta_off(wi.blocks), code_off(wi.blocks);
                for (uint32_t i = 0; i < wi.blocks; ++i) {
                    meta_off[i] = wi.table[i].meta_off;
                    code_off[i] = wi.table[i].code_off;
                }
                std::vector<float> rotations;
                {
                    const ptq::PtqRotation rot = static_cast<ptq::PtqRotation>(wi.rotation_mode);
                    for (uint32_t h = 0; h < wi.heads; ++h) {
                        std::vector<float> R;
                        ptq::ptq_make_rotation(wi.dim, wi.seed, wi.layer, wi.head + h, rot, R);
                        rotations.insert(rotations.end(), R.begin(), R.end());
                    }
                }
                const size_t elements = wi.elements;
                std::vector<float> cpu_rot;
                cpu_dequant_rotated(ec.wire, wi, cpu_rot);
                std::vector<float> dec;
                ptq::ptq_decode(ec.wire.data(), ec.wire.size(), dec);
                std::vector<float> R0(rotations.begin(),
                                      rotations.begin() + static_cast<size_t>(wi.dim) * wi.dim);

                // One heap-owned buffer set per memory mode; Steps point into
                // it, so the address must stay stable.
                struct BenchBufs {
                    Buf b_wire, b_meta, b_code, b_rot, b_out, b_flags, b_R;
                    DequantPush dp{};
                    RotateTiledPush rtp{};
                    RotateNaivePush rnp{};
                    Step sd{}, sr_naive{}, sr_tiled{};
                };
                auto make_bench_bufs = [&](MemMode mode) {
                    auto bb = std::make_unique<BenchBufs>();
                    bb->b_wire = make_buffer(ctx, wire_words * 4, mode);
                    bb->b_meta = make_buffer(ctx, meta_off.size() * 4, mode);
                    bb->b_code = make_buffer(ctx, code_off.size() * 4, mode);
                    bb->b_rot = make_buffer(ctx, elements * 4, mode);
                    bb->b_out = make_buffer(ctx, elements * 4, mode);
                    bb->b_flags = make_buffer(ctx, 64, mode);
                    bb->b_R = make_buffer(ctx, std::max<size_t>(rotations.size(), 1) * 4, mode);
                    upload(ctx, bb->b_wire, wire_u32.data(), wire_u32.size() * 4);
                    upload(ctx, bb->b_meta, meta_off.data(), meta_off.size() * 4);
                    upload(ctx, bb->b_code, code_off.data(), code_off.size() * 4);
                    upload(ctx, bb->b_R, rotations.data(), rotations.size() * 4);
                    uint32_t zf[16] = {0};
                    upload(ctx, bb->b_flags, zf, sizeof(zf));
                    bb->dp.block_size = wi.block_size;
                    bb->dp.elements = wi.elements;
                    bb->dp.blocks = wi.blocks;
                    bb->sd.pipe = &kernels.dequant;
                    bb->sd.bufs = {&bb->b_wire, &bb->b_meta, &bb->b_code, &bb->b_rot,
                                   &bb->b_flags};
                    bb->sd.push = &bb->dp;
                    bb->sd.push_size = sizeof(bb->dp);
                    bb->sd.groups = (wi.blocks + 63) / 64;
                    return bb;
                };
                auto set_rotate_step = [&](BenchBufs & bb, const RotVariant & rv) {
                    bb.rtp.dim = wi.dim;
                    bb.rtp.heads = wi.heads;
                    bb.rtp.row_width = wi.dim * wi.heads;
                    bb.rtp.rows = wi.rows;
                    bb.rtp.tile = rv.tile;
                    bb.rnp.dim = wi.dim;
                    bb.rnp.heads = wi.heads;
                    bb.rnp.total = wi.rows * wi.heads * wi.dim;
                    Step & s = rv.rows_per_group == 0 ? bb.sr_naive : bb.sr_tiled;
                    s.pipe = rv.pipe;
                    s.bufs = {&bb.b_R, &bb.b_rot, &bb.b_out, &bb.b_flags};
                    if (rv.rows_per_group == 0) {
                        s.push = &bb.rnp;
                        s.push_size = sizeof(bb.rnp);
                        s.groups = (bb.rnp.total + 63) / 64;
                    } else {
                        s.push = &bb.rtp;
                        s.push_size = sizeof(bb.rtp);
                        s.groups = ((wi.rows + rv.rows_per_group - 1) / rv.rows_per_group) *
                                   wi.heads;
                    }
                };

                ctx.mem.reset();
                auto bb_dev = make_bench_bufs(MemMode::Device);
                mem_dev_buffers = ctx.mem;
                ctx.mem.reset();
                auto bb_host = make_bench_bufs(MemMode::Host);
                mem_host_buffers = ctx.mem;

                const RotVariant naive{&kernels.rotate, 64, 0, 0, "naive-ls64"};
                set_rotate_step(*bb_dev, naive);
                set_rotate_step(*bb_host, naive);

                // CPU twins with per-round distributions.
                std::vector<float> twin(elements, 0.0f);
                const auto cpu_dequant_once = [&]() {
                    std::vector<float> out;
                    cpu_dequant_rotated(ec.wire, wi, out);
                };
                const auto cpu_rotate_once = [&]() {
                    for (uint32_t r = 0; r < wi.rows; ++r) {
                        cpu_rotate_inverse_f32(
                            R0, cpu_rot.data() + static_cast<size_t>(r) * wi.dim,
                            twin.data() + static_cast<size_t>(r) * wi.dim, wi.dim);
                    }
                };

                // Baseline rows: host-visible vs device-local, same kernels.
                PerfRow p_deq_dev = run_perf(
                    "dequant/device", "per-wire",
                    "PTQ 4-bit polar, 4096x64, 8192 blocks; CPU replica vs GPU shader",
                    bb_dev->sd, cpu_dequant_once, nullptr, 2, 5);
                PerfRow p_deq_host = run_perf(
                    "dequant/host", "per-wire",
                    "same kernel, host-visible coherent buffers (baseline memory path)",
                    bb_host->sd, nullptr, nullptr, 0, 5);
                PerfRow p_rot_base = run_perf(
                    "rotate/naive/device", "per-wire",
                    "inverse rotation, 4096 rows x 64 dim; baseline per-output dot product",
                    bb_dev->sr_naive, cpu_rotate_once, nullptr, 2, 5);
                perf.push_back(p_deq_dev);
                perf.push_back(p_deq_host);
                perf.push_back(p_rot_base);

                // Rotate kernel tuning: local size x rows per workgroup x
                // shared staging. Every combination is measured.
                static const RotVariantDesc kRotDescs[kRotVariants] = {
                    {"tiled-ls64/m1", 64, 1}, {"tiled-ls64/m4", 64, 4},
                    {"tiled-ls64/m8", 64, 8}, {"tiled-ls128/m1", 128, 1},
                    {"tiled-ls128/m4", 128, 4}, {"tiled-ls128/m8", 128, 8}};
                for (uint32_t vi = 0; vi < kRotVariants; ++vi) {
                    for (uint32_t tile : {0u, 64u}) {
                        RotVariant rv{&kernels.rotate_tiled[vi], kRotDescs[vi].local_size,
                                      kRotDescs[vi].rows_per_group, tile,
                                      kRotDescs[vi].name};
                        set_rotate_step(*bb_dev, rv);
                        const std::string nm = std::string(kRotDescs[vi].name) +
                                               (tile ? "/tile64" : "/direct");
                        PerfRow pr = run_perf(nm, "per-wire",
                                              "tiled rotate variant", bb_dev->sr_tiled,
                                              nullptr, nullptr, 0, 5);
                        RotTuneRow tr;
                        tr.variant = nm;
                        tr.local_size = kRotDescs[vi].local_size;
                        tr.rows_per_group = kRotDescs[vi].rows_per_group;
                        tr.tile = tile;
                        tr.variant_index = vi;
                        tr.gpu = pr.gpu;
                        tr.status = pr.status;
                        rot_tuning.push_back(tr);
                    }
                }
                // Deterministic pick: lowest p50, then lowest p90.
                RotVariant best = naive;
                {
                    double best_p50 = 1e300, best_p90 = 1e300;
                    for (const RotTuneRow & tr : rot_tuning) {
                        if (tr.gpu.n == 0) continue;
                        if (tr.gpu.p50 < best_p50 ||
                            (tr.gpu.p50 == best_p50 && tr.gpu.p90 < best_p90)) {
                            best_p50 = tr.gpu.p50;
                            best_p90 = tr.gpu.p90;
                            best.pipe = &kernels.rotate_tiled[tr.variant_index];
                            best.local_size = tr.local_size;
                            best.rows_per_group = tr.rows_per_group;
                            best.tile = tr.tile;
                            best.name = tr.variant.c_str();
                        }
                    }
                }
                kernels.best_rotate = best;
                set_rotate_step(*bb_dev, best);
                set_rotate_step(*bb_host, best);
                PerfRow p_rot_dev = run_perf(
                    "rotate/best/device", "per-wire",
                    std::string("tuned tiled rotate (") + best.name + ")",
                    bb_dev->sr_tiled, nullptr, nullptr, 0, 5);
                PerfRow p_rot_host = run_perf(
                    "rotate/best/host", "per-wire",
                    "same tuned kernel, host-visible coherent buffers",
                    bb_host->sr_tiled, nullptr, nullptr, 0, 5);
                perf.push_back(p_rot_dev);
                perf.push_back(p_rot_host);

                // Baseline vs tuned kernel outputs must be bit-identical.
                {
                    GpuRun gn = gpu_decode(ctx, kernels, ec.wire, wi, MemMode::Device, naive);
                    GpuRun gt = gpu_decode(ctx, kernels, ec.wire, wi, MemMode::Device, best);
                    rot_check.baseline = naive.name;
                    rot_check.tuned = best.name;
                    if (gn.status == "OK" && gt.status == "OK" &&
                        gn.rotated.size() == gt.rotated.size() &&
                        gn.full.size() == gt.full.size()) {
                        rot_check.dequant_bit_exact =
                            std::memcmp(gn.rotated.data(), gt.rotated.data(),
                                        gn.rotated.size() * sizeof(float)) == 0;
                        rot_check.rotate_bit_exact =
                            std::memcmp(gn.full.data(), gt.full.data(),
                                        gn.full.size() * sizeof(float)) == 0;
                        // Close the transitivity gap: validation rows check
                        // the default variant against the f32 twin, this probe
                        // checks the tuned variant against the same twin.
                        std::vector<float> twin(wi.elements, 0.0f);
                        for (uint32_t r = 0; r < wi.rows; ++r) {
                            cpu_rotate_inverse_f32(
                                R0, gt.rotated.data() + static_cast<size_t>(r) * wi.dim,
                                twin.data() + static_cast<size_t>(r) * wi.dim, wi.dim);
                        }
                        rot_check.tuned_vs_f32twin_mismatches =
                            compare(gt.full, twin).mismatches;
                        rot_check.status =
                            (rot_check.dequant_bit_exact && rot_check.rotate_bit_exact &&
                             rot_check.tuned_vs_f32twin_mismatches == 0)
                                ? "OK" : "RED:variant-mismatch";
                    } else {
                        rot_check.status = "RED:variant-run";
                    }
                }

                // Memory-placement comparison rows.
                auto mem_row = [&](const std::string & kernel, const PerfRow & host,
                                   const PerfRow & device) {
                    MemCompareRow mc;
                    mc.kernel = kernel;
                    mc.host = host.gpu;
                    mc.device = device.gpu;
                    if (host.gpu.p50 > 0.0 && device.gpu.p50 > 0.0) {
                        mc.speedup_device_vs_host = host.gpu.p50 / device.gpu.p50;
                        mc.status = "OK";
                    } else {
                        mc.status = "NODATA:no-timestamps";
                    }
                    mem_compare.push_back(mc);
                };
                mem_row("dequant", p_deq_host, p_deq_dev);
                mem_row("rotate", p_rot_host, p_rot_dev);

                // Attention-dot on a 512-token window, both memory modes.
                const uint32_t at = 512;
                std::vector<float> Ksub(static_cast<size_t>(at) * wi.dim);
                std::memcpy(Ksub.data(), dec.data(), Ksub.size() * 4);
                const size_t an = static_cast<size_t>(at) * at;
                std::vector<double> s64(an);
                std::vector<float> s32(an);
                const auto cpu_attn_f64 = [&]() {
                    for (uint32_t i = 0; i < at; ++i) {
                        for (uint32_t j = 0; j < at; ++j) {
                            double acc = 0.0;
                            for (uint32_t kk = 0; kk < wi.dim; ++kk) {
                                acc += static_cast<double>(Ksub[static_cast<size_t>(i) * wi.dim + kk]) *
                                       Ksub[static_cast<size_t>(j) * wi.dim + kk];
                            }
                            s64[static_cast<size_t>(i) * at + j] = acc;
                        }
                    }
                };
                const auto cpu_attn_f32 = [&]() {
                    for (uint32_t i = 0; i < at; ++i) {
                        for (uint32_t j = 0; j < at; ++j) {
                            float acc = 0.0f;
                            for (uint32_t kk = 0; kk < wi.dim; ++kk) {
                                acc = acc + Ksub[static_cast<size_t>(i) * wi.dim + kk] *
                                            Ksub[static_cast<size_t>(j) * wi.dim + kk];
                            }
                            s32[static_cast<size_t>(i) * at + j] = acc;
                        }
                    }
                };
                auto attn_bench = [&](MemMode mode) {
                    Buf bk = make_buffer(ctx, Ksub.size() * 4, mode);
                    Buf bs = make_buffer(ctx, an * 4, mode);
                    Buf bf = make_buffer(ctx, 64, mode);
                    upload(ctx, bk, Ksub.data(), Ksub.size() * 4);
                    uint32_t zf[16] = {0};
                    upload(ctx, bf, zf, sizeof(zf));
                    struct APush { uint32_t tokens, dim; float inv; } ap;
                    ap.tokens = at;
                    ap.dim = wi.dim;
                    ap.inv = 1.0f / std::sqrt(static_cast<float>(wi.dim));
                    Step as;
                    as.pipe = &kernels.attention;
                    as.bufs = {&bk, &bs, &bf};
                    as.push = &ap;
                    as.push_size = sizeof(ap);
                    as.groups = static_cast<uint32_t>((an + 63) / 64);
                    PerfRow pr = run_perf(
                        std::string("attention-dot/") + (mode == MemMode::Device ? "device" : "host"),
                        "per-512x512x64",
                        "scores = K K^T (one 512-token head); CPU f64/f32 reference vs GPU shader",
                        as, cpu_attn_f64, cpu_attn_f32, 1, 3);
                    destroy_buffer(ctx, bk);
                    destroy_buffer(ctx, bs);
                    destroy_buffer(ctx, bf);
                    return pr;
                };
                PerfRow p_attn_dev = attn_bench(MemMode::Device);
                PerfRow p_attn_host = attn_bench(MemMode::Host);
                perf.push_back(p_attn_dev);
                perf.push_back(p_attn_host);
                mem_row("attention-dot", p_attn_host, p_attn_dev);

                // Derived decode row (dequant + rotate, not a separate
                // submission): explicitly marked derived.
                {
                    PerfRow pr;
                    pr.name = "decode/device";
                    pr.unit = "per-wire";
                    pr.note = "DERIVED: dequant p50 + tuned rotate p50 (not a separate "
                              "measured submission); CPU includes envelope validation + "
                              "f64 rotation";
                    pr.gpu = p_rot_dev.gpu;
                    pr.gpu.p50 = p_deq_dev.gpu.p50 + p_rot_dev.gpu.p50;
                    pr.gpu.min = p_deq_dev.gpu.min + p_rot_dev.gpu.min;
                    pr.gpu.max = p_deq_dev.gpu.max + p_rot_dev.gpu.max;
                    pr.cpu = p_deq_dev.cpu;
                    pr.cpu.p50 = p_deq_dev.cpu.p50 + p_rot_base.cpu.p50;
                    pr.iters = opt.bench_iters;
                    pr.rounds = opt.perf_rounds;
                    pr.derived = true;
                    pr.status = "OK:derived";
                    perf.push_back(pr);
                }

                destroy_buffer(ctx, bb_dev->b_wire);
                destroy_buffer(ctx, bb_dev->b_meta);
                destroy_buffer(ctx, bb_dev->b_code);
                destroy_buffer(ctx, bb_dev->b_rot);
                destroy_buffer(ctx, bb_dev->b_out);
                destroy_buffer(ctx, bb_dev->b_flags);
                destroy_buffer(ctx, bb_dev->b_R);
                destroy_buffer(ctx, bb_host->b_wire);
                destroy_buffer(ctx, bb_host->b_meta);
                destroy_buffer(ctx, bb_host->b_code);
                destroy_buffer(ctx, bb_host->b_rot);
                destroy_buffer(ctx, bb_host->b_out);
                destroy_buffer(ctx, bb_host->b_flags);
                destroy_buffer(ctx, bb_host->b_R);
            } else {
                PerfRow fail;
                fail.name = "perf-setup";
                fail.note = "wire validation failed: " + ws;
                fail.status = ws;
                perf.push_back(fail);
            }
        }
    }
    mem_perf = ctx.mem;

    // ---- JSON output --------------------------------------------------------
    if (!opt.json_path.empty()) {
        std::ofstream os(opt.json_path);
        if (!os) die("json-output-unwritable");
        auto dist_js = [](const Dist & d) -> std::string {
            if (d.n == 0) return "{\"n\": 0, \"status\": " + js("NODATA:no-samples") + "}";
            return "{\"n\": " + std::to_string(d.n) + ", \"min\": " + num(d.min) +
                   ", \"p10\": " + num(d.p10) + ", \"p50\": " + num(d.p50) +
                   ", \"p90\": " + num(d.p90) + ", \"max\": " + num(d.max) +
                   ", \"mean\": " + num(d.mean) + "}";
        };
        auto regime_js = [](const std::vector<double> & loads,
                            const std::vector<std::string> & clocks) -> std::string {
            std::string s = "{\"load1_min\": ";
            const Dist ld = dist_of(loads);
            s += loads.empty() ? js("NODATA") : num(ld.min);
            s += ", \"load1_p50\": " + (loads.empty() ? js("NODATA") : num(ld.p50));
            s += ", \"load1_max\": " + (loads.empty() ? js("NODATA") : num(ld.max));
            s += ", \"gpu_clock_samples\": [";
            std::vector<std::string> uniq;
            for (const std::string & c : clocks) {
                if (std::find(uniq.begin(), uniq.end(), c) == uniq.end()) uniq.push_back(c);
            }
            for (size_t i = 0; i < uniq.size(); ++i) s += (i ? ", " : "") + js(uniq[i]);
            s += "]}";
            return s;
        };
        os << "{\n";
        os << " \"schema\": \"cyber-llama.kv-polar-gpu.v2\",\n";
        os << " \"gpu\": {\"name\": " << js(ctx.info.name)
           << ", \"vendor_id\": " << ctx.info.vendor_id
           << ", \"device_id\": " << ctx.info.device_id
           << ", \"api_version\": " << js(vk_version_str(ctx.info.api_version))
           << ", \"driver_name\": " << js(ctx.info.driver_name)
           << ", \"driver_info\": " << js(ctx.info.driver_info)
           << ", \"driver_version_raw\": " << ctx.info.driver_version
           << ", \"device_memory_bytes\": " << ctx.info.device_memory_bytes
           << ", \"shader_float64\": " << (ctx.info.fp64 ? "true" : "false")
           << ", \"timestamp_compute\": " << (ctx.info.timestamps ? "true" : "false")
           << ", \"timestamp_period_ns\": " << num(ctx.info.timestamp_period_ns)
           << ", \"max_workgroup_invocations\": " << ctx.info.max_workgroup_invocations
           << ", \"max_shared_memory\": " << ctx.info.max_shared_memory
           << ", \"max_storage_buffer_range\": " << ctx.info.max_storage_buffer_range
           << "},\n";
        os << " \"shaders\": [\n";
        struct ShaderRec { const char * name; const char * wg; const unsigned char * spv;
                           unsigned int len; };
        const ShaderRec shaders[9] = {
            {"ptq_dequant.comp", "local_size_x=64", ptq_dequant_comp_spv,
             ptq_dequant_comp_spv_len},
            {"ptq_rotate.comp", "local_size_x=64", ptq_rotate_comp_spv,
             ptq_rotate_comp_spv_len},
            {"ptq_attention.comp", "local_size_x=64", ptq_attention_comp_spv,
             ptq_attention_comp_spv_len},
            {"ptq_rotate_tiled_64_1.comp", "local_size_x=64",
             ptq_rotate_tiled_64_1_comp_spv, ptq_rotate_tiled_64_1_comp_spv_len},
            {"ptq_rotate_tiled_64_4.comp", "local_size_x=64",
             ptq_rotate_tiled_64_4_comp_spv, ptq_rotate_tiled_64_4_comp_spv_len},
            {"ptq_rotate_tiled_64_8.comp", "local_size_x=64",
             ptq_rotate_tiled_64_8_comp_spv, ptq_rotate_tiled_64_8_comp_spv_len},
            {"ptq_rotate_tiled_128_1.comp", "local_size_x=128",
             ptq_rotate_tiled_128_1_comp_spv, ptq_rotate_tiled_128_1_comp_spv_len},
            {"ptq_rotate_tiled_128_4.comp", "local_size_x=128",
             ptq_rotate_tiled_128_4_comp_spv, ptq_rotate_tiled_128_4_comp_spv_len},
            {"ptq_rotate_tiled_128_8.comp", "local_size_x=128",
             ptq_rotate_tiled_128_8_comp_spv, ptq_rotate_tiled_128_8_comp_spv_len},
        };
        for (int i = 0; i < 9; ++i) {
            os << "  {\"name\": " << js(shaders[i].name)
               << ", \"entry_point\": \"main\", \"workgroup\": " << js(shaders[i].wg)
               << ", \"spirv_bytes\": " << shaders[i].len
               << ", \"spirv_sha256\": " << js(sha256_hex(shaders[i].spv, shaders[i].len))
               << "}" << (i < 8 ? "," : "") << "\n";
        }
        os << " ],\n";
        os << " \"fixtures\": [\n";
        for (size_t i = 0; i < fixtures.size(); ++i) {
            const Fixture & f = fixtures[i];
            os << "  {\"name\": " << js(f.name) << ", \"kind\": " << js(f.kind)
               << ", \"source\": " << js(f.source) << ", \"sha256\": " << js(f.sha256)
               << ", \"file_bytes\": " << f.file_bytes << ", \"slots\": " << f.slots
               << ", \"kv_heads\": " << f.kv_heads << ", \"head_dim\": " << f.head_dim
               << ", \"tokens\": " << f.tokens
               << ", \"pairs_total\": " << f.pairs_total
               << ", \"pairs_used\": " << f.pairs.size()
               << "}" << (i + 1 < fixtures.size() ? "," : "") << "\n";
        }
        os << " ],\n";
        // Bundle dedup: unique bundles plus every duplicate skipped by SHA.
        os << " \"bundles\": {\"unique\": " << fixtures.size()
           << ", \"duplicates_skipped\": " << skipped_bundles.size()
           << ", \"skipped\": [";
        for (size_t i = 0; i < skipped_bundles.size(); ++i) {
            const SkippedBundle & sb = skipped_bundles[i];
            os << "{\"path\": " << js(sb.path) << ", \"sha256\": " << js(sb.sha256)
               << ", \"reason\": " << js(sb.reason) << ", \"duplicate_of\": "
               << js(sb.duplicate_of) << "}" << (i + 1 < skipped_bundles.size() ? ", " : "");
        }
        os << "], \"dims_exercised\": {";
        {
            std::map<std::string, std::vector<uint32_t>> dims;
            for (const Row & r : rows) {
                if (r.status != "OK") continue;
                auto & v = dims[r.fixture];
                if (std::find(v.begin(), v.end(), r.dim) == v.end()) v.push_back(r.dim);
            }
            size_t i = 0;
            for (auto & [name, v] : dims) {
                os << (i++ ? ", " : "") << js(name) << ": [";
                for (size_t j = 0; j < v.size(); ++j) os << (j ? ", " : "") << v[j];
                os << "]";
            }
        }
        os << "}},\n";
        os << " \"cross_mode\": {\"mode\": " << js(mem_mode_name(MemMode::Device))
           << ", \"device_vs_host_bit_exact\": [";
        for (size_t i = 0; i < cross_checks.size(); ++i) {
            const CrossModeCheck & cc = cross_checks[i];
            os << "{\"fixture\": " << js(cc.fixture) << ", \"config\": " << js(cc.config)
               << ", \"dim\": " << cc.dim << ", \"tokens\": " << cc.tokens
               << ", \"dequant_bit_exact\": " << (cc.dequant_bit_exact ? "true" : "false")
               << ", \"rotate_bit_exact\": " << (cc.rotate_bit_exact ? "true" : "false")
               << ", \"status\": " << js(cc.status) << "}"
               << (i + 1 < cross_checks.size() ? ", " : "");
        }
        auto mem_js = [](const MemStats & m) -> std::string {
            return "{\"device_local_bytes\": " + std::to_string(m.device_local_bytes) +
                   ", \"host_visible_bytes\": " + std::to_string(m.host_visible_bytes) +
                   ", \"device_local_allocs\": " + std::to_string(m.device_local_allocs) +
                   ", \"host_visible_allocs\": " + std::to_string(m.host_visible_allocs) +
                   ", \"staging_bytes_transient\": " + std::to_string(m.staging_bytes) +
                   ", \"staging_allocs\": " + std::to_string(m.staging_allocs) +
                   ", \"upload_bytes\": " + std::to_string(m.upload_bytes) +
                   ", \"readback_bytes\": " + std::to_string(m.readback_bytes) +
                   ", \"uploads\": " + std::to_string(m.uploads) +
                   ", \"readbacks\": " + std::to_string(m.readbacks) + "}";
        };
        os << "], \"attention_bit_exact\": "
           << js([&] {
                  uint32_t n = 0, ok = 0;
                  for (const AttnRow & a : attn_rows) {
                      ++n;
                      if (a.cross_mode_bit_exact) ++ok;
                  }
                  return std::to_string(ok) + "/" + std::to_string(n);
              }())
           << ", \"memory_accounting\": {\"validation_phase\": " << mem_js(mem_validation)
           << ", \"perf_device_decode_buffers\": " << mem_js(mem_dev_buffers)
           << ", \"perf_host_decode_buffers\": " << mem_js(mem_host_buffers)
           << ", \"perf_phase_total\": " << mem_js(mem_perf)
           << ", \"note\": " << js("validation_phase mixes the device-local decode path with the host-visible cross-check probes; staging buffers are transient and counted separately") << "}},\n";
        os << " \"validation\": {\n";
        os << "  \"rows\": [\n";
        for (size_t i = 0; i < rows.size(); ++i) {
            const Row & r = rows[i];
            os << "   {\"fixture\": " << js(r.fixture) << ", \"slice\": " << js(r.slice)
               << ", \"config\": " << js(r.config) << ", \"tokens\": " << r.tokens
               << ", \"dim\": " << r.dim << ", \"elements\": " << r.elements
               << ", \"blocks\": " << r.blocks << ", \"bits_min\": " << r.bits_min
               << ", \"bits_max\": " << r.bits_max << ", \"raw_blocks\": " << r.raw_blocks
               << ", \"residual_blocks\": " << r.residual_blocks
               << ", \"rotation_mode\": " << r.rotation_mode
               << ", \"wire_bytes\": " << r.wire_bytes
               << ", \"dequant_n\": " << r.dequant_vs_cpu.n
               << ", \"dequant_mismatches\": " << r.dequant_vs_cpu.mismatches
               << ", \"dequant_max_ulp\": " << r.dequant_vs_cpu.max_ulp
               << ", \"full_n\": " << r.full_vs_cpu.n
               << ", \"full_max_abs\": " << num(r.full_vs_cpu.max_abs)
               << ", \"full_max_rel\": " << num(r.full_vs_cpu.max_rel)
               << ", \"full_rmse\": " << num(r.full_vs_cpu.rmse)
               << ", \"full_rel_fro\": " << num(r.full_vs_cpu.rel_fro)
               << ", \"full_cosine\": " << num(r.full_vs_cpu.cosine)
               << ", \"full_max_ulp\": " << r.full_vs_cpu.max_ulp
               << ", \"f32twin_mismatches\": " << r.full_vs_f32twin.mismatches
               << ", \"f32twin_max_ulp\": " << r.full_vs_f32twin.max_ulp
               << ", \"gpu_nonfinite\": " << (r.gpu_nonfinite ? "true" : "false")
               << ", \"gpu_us_dequant\": " << num(r.gpu_us_dequant)
               << ", \"gpu_us_rotate\": " << num(r.gpu_us_rotate)
               << ", \"status\": " << js(r.status) << "}"
               << (i + 1 < rows.size() ? "," : "") << "\n";
        }
        os << "  ],\n";
        os << "  \"summary\": {\"rows\": " << rows.size() << ", \"ok\": " << ok_rows
           << ", \"red\": " << red_rows << ", \"nodata\": " << nodata_rows
           << ", \"codec_limit_nodata_rows\": " << dim_limit_rows
           << ", \"dequant_exact_rows\": " << dequant_exact_rows
           << ", \"dequant_values_compared\": " << dequant_compared
           << ", \"dequant_values_mismatched\": " << dequant_mismatched
           << ", \"full_values_compared\": " << full_compared
           << ", \"wire_corpus_sha256\": " << js(sha256_hex(wire_corpus.data(), wire_corpus.size()))
           << ", \"wire_corpus_bytes\": " << wire_corpus.size()
           << ", \"worst_full_max_rel\": " << num(worst_full_rel)
           << ", \"worst_full_rel_fro\": " << num(worst_full_rel_fro)
           << ", \"worst_full_max_ulp\": " << worst_full_ulp << "}\n";
        os << " },\n";
        os << " \"guards\": [\n";
        for (size_t i = 0; i < guards.size(); ++i) {
            const Guard & g = guards[i];
            os << "  {\"name\": " << js(g.name) << ", \"expected\": " << js(g.expected)
               << ", \"observed\": " << js(g.observed) << ", \"status\": " << js(g.status)
               << "}" << (i + 1 < guards.size() ? "," : "") << "\n";
        }
        os << " ],\n";
        os << " \"guards_summary\": {\"ok\": " << guards_ok << ", \"red\": " << guards_red
           << ", \"nodata\": " << guards_nodata << "},\n";
        os << " \"attention_proxy\": {\n";
        os << "  \"rows\": [\n";
        for (size_t i = 0; i < attn_rows.size(); ++i) {
            const AttnRow & a = attn_rows[i];
            os << "   {\"fixture\": " << js(a.fixture) << ", \"config\": " << js(a.config)
               << ", \"tokens\": " << a.tokens
               << ", \"dim\": " << a.dim
               << ", \"gpu_vs_f32_max_abs\": " << num(a.gpu_vs_f32.max_abs)
               << ", \"gpu_vs_f32_max_rel\": " << num(a.gpu_vs_f32.max_rel)
               << ", \"gpu_vs_f32_mismatches\": " << a.gpu_vs_f32.mismatches
               << ", \"kl_gpu_vs_f64ref\": " << num(a.kl_gpu_vs_ref)
               << ", \"kl_f32twin_vs_f64ref\": " << num(a.kl_f32_vs_ref)
               << ", \"cross_mode_bit_exact\": " << (a.cross_mode_bit_exact ? "true" : "false")
               << ", \"gpu_us\": " << num(a.gpu_us)
               << ", \"cpu_us_f64\": " << num(a.cpu_us_f64)
               << ", \"cpu_us_f32\": " << num(a.cpu_us_f32)
               << ", \"status\": " << js(a.status) << "}"
               << (i + 1 < attn_rows.size() ? "," : "") << "\n";
        }
        os << "  ]\n";
        os << " },\n";
        os << " \"perf\": {\n";
        os << "  \"rows\": [\n";
        for (size_t i = 0; i < perf.size(); ++i) {
            const PerfRow & p = perf[i];
            os << "   {\"name\": " << js(p.name) << ", \"unit\": " << js(p.unit)
               << ", \"note\": " << js(p.note)
               << ", \"derived\": " << (p.derived ? "true" : "false")
               << ", \"iters\": " << p.iters << ", \"rounds\": " << p.rounds
               << ", \"gpu_us\": " << dist_js(p.gpu)
               << ", \"wall_us_per_iter\": " << dist_js(p.wall)
               << ", \"cpu_us\": " << dist_js(p.cpu)
               << ", \"cpu_f32_us\": " << dist_js(p.cpu2)
               << ", \"load_regime\": " << regime_js(p.loads, p.clocks)
               << ", \"status\": " << js(p.status) << "}"
               << (i + 1 < perf.size() ? "," : "") << "\n";
        }
        os << "  ],\n";
        os << "  \"rotate_tuning\": [\n";
        for (size_t i = 0; i < rot_tuning.size(); ++i) {
            const RotTuneRow & t = rot_tuning[i];
            os << "   {\"variant\": " << js(t.variant) << ", \"local_size\": " << t.local_size
               << ", \"rows_per_group\": " << t.rows_per_group
               << ", \"gpu_us\": " << dist_js(t.gpu)
               << ", \"status\": " << js(t.status) << "}"
               << (i + 1 < rot_tuning.size() ? "," : "") << "\n";
        }
        os << "  ],\n";
        os << "  \"memory_compare\": [\n";
        for (size_t i = 0; i < mem_compare.size(); ++i) {
            const MemCompareRow & m = mem_compare[i];
            os << "   {\"kernel\": " << js(m.kernel)
               << ", \"host_visible_us\": " << dist_js(m.host)
               << ", \"device_local_us\": " << dist_js(m.device)
               << ", \"speedup_device_vs_host\": " << num(m.speedup_device_vs_host)
               << ", \"status\": " << js(m.status) << "}"
               << (i + 1 < mem_compare.size() ? "," : "") << "\n";
        }
        os << "  ],\n";
        os << "  \"rotate_variant_check\": {\"baseline\": " << js(rot_check.baseline)
           << ", \"tuned\": " << js(rot_check.tuned)
           << ", \"dequant_bit_exact\": " << (rot_check.dequant_bit_exact ? "true" : "false")
           << ", \"rotate_bit_exact\": " << (rot_check.rotate_bit_exact ? "true" : "false")
           << ", \"tuned_vs_f32twin_mismatches\": " << rot_check.tuned_vs_f32twin_mismatches
           << ", \"status\": " << js(rot_check.status) << "},\n";
        os << "  \"selected_rotate\": {\"name\": " << js(kernels.best_rotate.name)
           << ", \"local_size\": " << kernels.best_rotate.local_size
           << ", \"rows_per_group\": " << kernels.best_rotate.rows_per_group << "}\n";
        os << " },\n";
        os << " \"timing_protocol\": {\"perf_rounds\": " << opt.perf_rounds
           << ", \"bench_iters\": " << opt.bench_iters
           << ", \"interleaved\": \"per round: GPU dispatch batch, then CPU twin; loadavg and GPU clock sampled at round start\""
           << ", \"loadavg_start\": " << num(run_load_start)
           << ", \"loadavg_end\": " << num(read_loadavg1())
           << ", \"gpu_clock_start\": " << js(run_clock_start)
           << ", \"gpu_clock_end\": " << js(read_gpu_clock())
           << ", \"quiet_wait\": {\"requested\": " << (quiet.requested ? "true" : "false")
           << ", \"timeout_s\": " << num(quiet.timeout_s)
           << ", \"threshold_load1\": " << num(quiet.threshold)
           << ", \"waited_s\": " << num(quiet.waited_s)
           << ", \"load_before\": " << num(quiet.load_before)
           << ", \"load_after\": " << num(quiet.load_after)
           << ", \"reached\": " << (quiet.reached ? "true" : "false")
           << ", \"status\": " << js(quiet.requested
                                        ? (quiet.reached ? "OK" : "NODATA:quiet-window-timeout")
                                        : "NODATA:not-requested") << "}"
           << ", \"notes\": ["
           << js("GPU times are Vulkan timestamp-query kernel times; wall_us_per_iter includes submit+wait amortized over iterations.")
           << ", " << js("CPU times are single-process steady_clock timings on the same shared host.")
           << ", " << js("Every row reports min/p10/p50/p90/max plus the observed loadavg and DPM clock; nothing is averaged into a single number.")
           << ", " << js("The RX6600 is shared with other agent lanes: p10/p90 spread is contention, not a quiet-machine claim.")
           << "]},\n";
        os << " \"execution_class\": \"CLASSICAL_GPU_VULKAN_COMPUTE_NO_QUANTUM\",\n";
        os << " \"codec_execution_class\": " << js(ptq::ptq_execution_class()) << ",\n";
        os << " \"avx2_available\": " << (ptq::ptq_avx2_available() ? "true" : "false") << ",\n";
        os << " \"limits\": [\n";
        os << "  \"Single-host, shared GPU (multiple concurrent agent lanes): timings are noisy; distributions and the load/clock regime are reported, not a quiet-machine microbenchmark.\",\n";
        os << "  \"The rotate kernel accumulates in f32 with i strictly ascending (no FMA), so it is bit-exact against the f32 CPU twin but matches the shipped f64-accumulating decoder only within the reported Frobenius/cosine tolerance.\",\n";
        os << "  \"The attention proxy is one head, non-causal, and scored on dequantized keys; it ranks the codec path, it is not a downstream quality claim.\",\n";
        os << "  \"Polar runs at every head dim <= kPtqMaxDim; above kPtqMaxPolarDim the codec uses its documented bounded block-polar construction (no full d x d polar factor).\",\n";
        os << "  \"No quantum algorithm, quantum speedup or hardware claim is made.\"\n";
        os << " ]\n";
        os << "}\n";
        os.close();
    }

    // ---- Console summary ----------------------------------------------------
    std::printf("%-26s %-28s %6s %10s %8s %8s %8s %s\n", "fixture", "config",
                "blocks", "dequant_mm", "full_rel", "full_ulp", "gpu_us", "status");
    for (const Row & r : rows) {
        std::printf("%-26.26s %-28.28s %6u %10llu %8.2e %8llu %8.1f %s\n",
                    (r.fixture + "/" + r.slice).c_str(), r.config.c_str(), r.blocks,
                    static_cast<unsigned long long>(r.dequant_vs_cpu.mismatches),
                    r.full_vs_cpu.max_rel,
                    static_cast<unsigned long long>(r.full_vs_cpu.max_ulp),
                    r.gpu_us_dequant + r.gpu_us_rotate, r.status.c_str());
    }
    std::printf("validation: rows=%zu ok=%u red=%u nodata=%u dequant_exact_rows=%u "
                "dequant_mismatched=%llu/%llu worst_max_rel=%.3e worst_rel_fro=%.3e "
                "worst_ulp=%llu\n",
                rows.size(), ok_rows, red_rows, nodata_rows, dequant_exact_rows,
                static_cast<unsigned long long>(dequant_mismatched),
                static_cast<unsigned long long>(dequant_compared), worst_full_rel,
                worst_full_rel_fro, static_cast<unsigned long long>(worst_full_ulp));
    std::printf("guards: ok=%u red=%u nodata=%u\n", guards_ok, guards_red, guards_nodata);
    for (const Guard & g : guards) {
        std::printf("  guard %-34s expected=%-32s observed=%s\n", g.name.c_str(),
                    g.expected.c_str(), g.observed.c_str());
    }
    for (const AttnRow & a : attn_rows) {
        std::printf("attention %-30s tokens=%u dim=%u gpu_vs_f32_rel=%.3e kl_gpu=%.3e "
                    "kl_f32=%.3e gpu_us=%.1f cpu_f64_us=%.1f xmode_exact=%s\n",
                    a.fixture.c_str(), a.tokens, a.dim, a.gpu_vs_f32.max_rel,
                    a.kl_gpu_vs_ref, a.kl_f32_vs_ref, a.gpu_us, a.cpu_us_f64,
                    a.cross_mode_bit_exact ? "yes" : "no");
    }
    for (const PerfRow & p : perf) {
        std::printf("perf %-26s gpu_p50=%10.3f [p10 %.3f p90 %.3f] cpu_p50=%10.1f "
                    "wall_p50=%8.2f %s\n",
                    p.name.c_str(), p.gpu.p50, p.gpu.p10, p.gpu.p90, p.cpu.p50,
                    p.wall.p50, p.status.c_str());
    }
    for (const RotTuneRow & t : rot_tuning) {
        std::printf("rotate-tuning %-28s p50=%9.3f p90=%9.3f\n", t.variant.c_str(),
                    t.gpu.p50, t.gpu.p90);
    }
    for (const MemCompareRow & m : mem_compare) {
        std::printf("memory %-14s host_p50=%9.3f device_p50=%9.3f device/host=%6.3f\n",
                    m.kernel.c_str(), m.host.p50, m.device.p50, m.speedup_device_vs_host);
    }
    std::printf("selected rotate: %s (local_size=%u rows/group=%u) variant_bit_exact=%s\n",
                kernels.best_rotate.name, kernels.best_rotate.local_size,
                kernels.best_rotate.rows_per_group, rot_check.status.c_str());

    destroy_pipe(ctx, kernels.dequant);
    destroy_pipe(ctx, kernels.rotate);
    for (Pipe & p : kernels.rotate_tiled) destroy_pipe(ctx, p);
    destroy_pipe(ctx, kernels.attention);
    vkDestroyCommandPool(ctx.device, ctx.cmd_pool, nullptr);
    vkDestroyDevice(ctx.device, nullptr);
    vkDestroyInstance(ctx.instance, nullptr);
    return (red_rows == 0 && guards_red == 0 && attn_red == 0 &&
            rot_check.status.rfind("RED", 0) != 0) ? 0 : 1;
}
